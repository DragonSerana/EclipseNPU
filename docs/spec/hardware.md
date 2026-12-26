# EclipseNPU 硬件设计规格（v0.3 / RTL 目标）

> 这份文档定义 EclipseNPU 的硬件结构和 RTL 实现规范，作为 **C++ 架构模拟器（`--mode=arch`）** 和 **SystemVerilog RTL** 的共同依据。
>
> 保留现有 v0.2 指令 100% 兼容：旧指令全部落在 `UB`（即原来的 512KB 主 SRAM）里，存量测试不用改；新特性（`L0A/L0B/L0C`、`MTE / Fixpipe`、事件同步、标量寄存器）以增量方式加进来，方便直接对比优化前后的真实周期差。

---

## 1. 整体结构

核心思路：前端用极简 `Scalar Frontend / Sequencer` 取指发指令，后端分 **DMA、MTE / Fixpipe、TU / Cube、VU** 四个执行引擎并行干活；片上用软件显式管理的 Scratchpad（`UB + L0A/L0B/L0C`），不做硬件 Cache。

```text
                      Host（把指令流、描述符、权重写进 DDR）
                                         │
                                         ▼
                  ┌─────────────────────────────────────────────┐
                  │               DDR 行为模型                  │
                  │   2GB，16B 突发，32B/拍 半双工共享总线       │
                  │   读延迟 40 拍 / 写延迟 20 拍，最多 16 个在飞│
                  └─────────┬─────────────────────────┬─────────┘
                            │ 取指（8B/条，256B 缓存）  │ 数据（32B/拍）
                            ▼                         ▼
            ┌───────────────────────────┐     ┌──────────────┐
            │ Scalar Frontend/Sequencer │     │   DMA 引擎   │
            │  16×32b 标量寄存器 s0..s15│     │   2D Stride  │
            │  简单循环/地址偏移 + 解码  │     │  Load/Store  │
            │  事件同步 e0..e7 / SYNC   │     └──────┬───────┘
            └───┬──────┬──────┬──────┬──┘            │ 32B/拍
          DMA_Q │MTE_Q │CUBE_Q│ VEC_Q│               ▼
                │      │      │      │   ┌───────────────────────────────┐
                │      │      │      │   │  UB (Unified Buffer, 512 KB)  │
                │      │      │      │   │  32 Bank × 16KB，4B/Bank，1RW │
                │      │      │      │   │  读延迟 1 拍，固定优先级仲裁   │
                │      │      │      │   └──┬───────────┬─────────────┬──┘
                │      │      │      │      │           │             │
                │      │      │      │      │ 64B/拍    │ 读 64B/拍    │ 写 32B/拍
                │      │      │      │      ▼           ▼             ▲
                │      ▼      │      │ ┌──────────┐  ┌────────────────┴──────────┐
                │  ┌──────────┴──┐   │ │MTE/Fixp  │  │  VU (Vector / SFU / Red)  │
                │  │  片上搬运    │◄──┼─┤UB→L0A/B  │  │ EWISE： 16 fp16/拍        │
                │  │ 16×16 转置  │   │ │L0C→UB    │  │ SFU：    8 fp16/拍        │
                │  │ fp32→fp16   │   │ └────┬─────┘  │ REDUCE：16→1 fp32 树      │
                │  └──────┬──────┘   │      │        │ 内置 256B 广播缓存        │
                │         │          │      │        └───────────────────────────┘
                │         ▼          │      ▼
                │  ┌─────────────┐ ┌──────────────┐
                │  │ L0A (64KB)  │ │ L0B (64KB)   │
                │  │ 16 Bank×4KB │ │ 16 Bank×4KB  │
                │  │ 32B/拍 无冲突│ │ 32B/拍 无冲突 │
                │  └──────┬──────┘ └──────┬───────┘
                │         └───────┬───────┘
                │                 ▼
                │  ┌──────────────────────────────┐
                │  │   TU / Cube（16×16 OS）       │
                │  │   256 次 fp16 MAC/拍 (fp32加) │
                │  └──────────────┬───────────────┘
                │                 │ 64B/拍（fp32）
                │                 ▼
                │  ┌──────────────────────────────┐
                │  │  L0C / ACC（64KB，fp32 累加） │
                │  │  16,384 个 fp32（可放 128²）  │
                │  └──────────────────────────────┘
```

### 几个关键设计取舍（和写算子的关系）

1. **为什么拆出 `L0A / L0B / L0C`，而不是全塞进 512KB `UB`**：
   前面做 bank SRAM 实验已经证实，矩阵乘读 A 和读 B 如果共用同一组 bank 会互相打架；而且 `Q@K^T` 按列读行主序矩阵会撞 16 路 bank 冲突。拆出专用输入缓存 + 独立 fp32 累加缓存后，既隔离了端口竞争，又消除了大 K 分块时每块写回 fp16 的舍入误差。
2. **为什么 `VU` 只做 16 路，不像旧模型那样写 128 路**：
   128 路逐元素一拍要吞吐 768B（读两个、写一个），片上 `UB` 带宽根本供不起。真实 NPU 里 `VU` 吞吐本来就远小于 `Cube`（约 1:16），这会直接影响算子融合和 tiling 决策。
3. **为什么只做极简 `Scalar Frontend / Sequencer`，不上完整 RISC-V**：
   核心需求只是让 Decode 阶段每步换 `pos` 时能复用同一份指令流、顺带支持简单循环计数。16 个 32 位寄存器 + 5 条标量指令就够用，没必要背一套通用 CPU 的验证负担。
4. **为什么保留 `UB` 兼容模式**：
   `MATMUL` 按操作数地址自动判断：落在 `0x1000_0000` 区间就走 `UB` 兼容通路（记真实的 bank 冲突，写回 fp16）；落在 `L0A / L0B / L0C` 就走无冲突高速通路。这样既不破坏存量测试，又能直观测出编译器做分层布局和转置带来的真实加速。

---

## 2. 地址空间与片上存储

全芯片 32 位字节寻址、小端序。片上总容量 `512 + 64 + 64 + 64 = 704 KB`。

| 区域 | 地址范围 | 容量 | 组织方式 | 用途 |
| --- | --- | --- | --- | --- |
| **UB** | `0x1000_0000 - 0x1007_FFFF` | 512 KB | 32 Bank × 16KB，4B/Bank，1RW，读延迟 1 拍 | 通用片上缓存（对应 v0.2 的 SRAM）：DMA 落脚点、`VU` 读写、v0.2 兼容区 |
| **L0A** | `0x1008_0000 - 0x1008_FFFF` | 64 KB | 16 Bank × 4KB，2B/Bank，1R1W | `Cube` 左矩阵（A）专用缓存，32B/拍 无冲突 |
| **L0B** | `0x1009_0000 - 0x1009_FFFF` | 64 KB | 16 Bank × 4KB，2B/Bank，1R1W | `Cube` 右矩阵（B）专用缓存，32B/拍 无冲突 |
| **L0C (ACC)** | `0x100A_0000 - 0x100A_FFFF` | 64 KB | 16 Bank × 4KB，4B/Bank，1R1W | `Cube` 专用 fp32 累加区（16,384 个 fp32，可放 128×128 或双缓冲 2×64×128） |
| **DDR 命令区** | `0x4000_0000 - 0x4000_FFFF` | 64 KB | 外部 DDR 低 64KB | Host 写入的指令流和描述符 |
| **DDR 数据区** | `0x4001_0000 - 0xBFFF_FFFF` | ~2 GB | 外部 DDR 数据区 | 模型权重（Qwen2.5-0.5B fp16 约 1.14GB）、激活、KV Cache |

### UB 的 Bank 映射与仲裁

- 字交织映射：`bank_id = (addr >> 2) & 0x1F`，`bank_offset = addr >> 7`。
- 固定优先级：`DMA > MTE/Cube > VU`。
- 同一拍有 `k` 个请求撞到同一个 bank 时，只放行优先级最高的 1 个，其余反压等待，并把 `k - 1` 计入 `perf_ub_bank_stall_cycles`。

---

## 3. 五个硬件子系统

### 3.1 Scalar Frontend / Sequencer

- **取指与解码**：从 DDR `0x4000_0000` 顺序读 8B 指令 `(opcode, descPtr)` 和对应描述符；内置 256B 取指缓存（I-Buffer）隐藏顺序取指延迟，冷启动或跳转未命中时付一次 DDR 读延迟。
- **标量寄存器（v0.3）**：16 个 32 位寄存器 `s0..s15`（`s0` 恒为 0）。Host 可在运行前写入初始值（比如当前 Decode 步数 `pos`）。支持 `S_MOVI`、`S_ADDI`、`S_MULI`、`S_ADD`、`S_BNE`，单拍在前端完成；DMA / MTE 描述符允许地址按 `base + s[reg]` 叠加偏移。
- **四条发射队列**：`DMA_Q`、`MTE_Q`、`CUBE_Q`、`VEC_Q`，每条深度 4。同队列内按顺序执行，不同队列之间并发。
- **同步机制**：
  - 8 个事件槽 `e0..e7`：`SET_EVENT(engine, id)` 插在对应引擎队尾，等前面指令全做完置 1；`WAIT_EVENT(engine, id)` 阻塞等待方队列直到置 1 并清零，不影响其他队列。
  - 保留 `SYNC` 作为全机屏障，清空 4 条队列并等所有 DDR 写返回。
  - 硬件不做自动地址冲突检测，RAW/WAR/WAW 由编译器插同步保证，仿真时开断言抓竞争。

### 3.2 DMA 引擎

- **通路**：`DDR ↔ UB`，或 `DDR → L0A / L0B` 直接加载权重。共享半双工 DDR 总线，带宽 `32 B/拍`（最多 2 个 16B 突发）。
- **DDR 行为模型**：
  - 最小突发粒度 16B，未对齐或行尾不足 16B 按完整 16B 计费；
  - 读延迟 40 拍、写延迟 20 拍（压测时支持 10~80 拍随机抖动）；
  - 最大在飞请求 16 个（读/写各 16）；可选 4KB 翻页惩罚 12 拍。
- **2D 地址生成**：按 `(rows, cols, srcStride, dstStride)` 连续生成请求，跨行无气泡，起始地址要求 16B 对齐。

### 3.3 MTE / Fixpipe（片上搬运与写回）

- **带宽**：纯片上 `64 B/拍`（32 个 fp16 或 16 个 fp32），不占 DDR 带宽。
- **两条操作**：
  - `MTE_LOAD`（`UB → L0A / L0B`）：2D 切片搬运，支持随路做 **16×16 块转置**（把 `Q@K^T` 的列访问转成行连续，消掉 bank 冲突）。
  - `FIXPIPE_STORE`（`L0C fp32 → UB fp16`）：按 IEEE 754 RNE 舍入写回，可选顺带融合 bias 或 ReLU。

### 3.4 TU / Cube（16×16 Output-Stationary）

- **吞吐**：16×16 = 256 个 PE，每个 PE 持 1 个 fp32 累加器；每拍读 16 个 A（32B）+ 16 个 B（32B）= 64B，做 256 次 `fp16 × fp16 + fp32`。
- **分块与单块周期**：
  - 按 `16×16` 遍历指令给定的 `(M, N, K)`，共 `ceil(M/16) × ceil(N/16)` 个输出子块。
  - 每个子块周期 = `[累加初值预加载] + K + 流水排空(6 拍) + [写回] + [UB bank 冲突停顿]`：
    - `L0A / L0B / L0C` 模式：预加载 16 拍（fp32）、0 冲突、写回 16 拍；
    - `UB` 兼容模式：预加载 8 拍（fp16）、按地址算真实 bank 冲突、写回 8 拍。
- **尾块处理**：`M` 或 `N` 不是 16 倍数时屏蔽越界 PE 写使能，**不省拍数**。Decode 时 `M=1`，有效 PE 只有 1/16（6.25%）。
- **数值规则**：`fp16 × fp16` 在 fp32 内精确，块内按 `k = 0..K-1` 顺序做 fp32 RNE 累加。走 `L0C` 时跨 K 块零 fp16 舍入；走 `UB` 兼容模式时每块写回舍入一次 fp16。

### 3.5 VU（Vector / SFU / Reduce）

共用一组 `UB` 接口（读最大 64B/拍，写最大 32B/拍），同一拍只执行一条向量指令。

| 子单元 | 操作 | 吞吐 | 流水深度 | 实现与数值规则 |
| --- | --- | --- | --- | --- |
| **EWISE ALU** | `ADD / SUB / MUL` | 16 fp16/拍 | 4 拍 | 读 16 lhs + 16 rhs（64B），写 16 dst（32B）；fp32 计算 + RNE 转 fp16 |
| **广播缓存** | `rhsBlk / rhsStride` | 0 额外读 | 按块预加载 | 内置 256B（128 个 fp16）RHS 缓存，行/列广播和 RoPE 重复读不反复抢 `UB` |
| **EWISE DIV** | `DIV` | 8 fp16/拍 | 10 拍 | 复用 SFU 求倒数 `rcp(rhs)`（查表 + 1 次牛顿迭代）再乘 `lhs` |
| **ACT RELU** | `RELU` | 16 fp16/拍 | 2 拍 | 符号位清零，受 32B/拍写口限制 |
| **SFU EXP** | `EXP` | 8 fp16/拍 | 8 拍 | `2^n · 2^f`，64 项 ROM 查表 + 线性插值，正规域 ≤ 1 ulp，溢出出 `inf` |
| **SFU RSQRT** | `RSQRT` | 8 fp16/拍 | 10 拍 | 64 项 ROM 查表 + 线性插值 + 1 次牛顿迭代，正规域 0 ulp |
| **SFU SILU** | `SILU` | 8 fp16/拍 | 16 拍 | 复用 EXP + `1+exp(-x)` + 倒数 + 乘法，正规域 ≤ 1 ulp |
| **REDUCE** | `MAX / SUM / SQUARE_SUM / ARGMAX` | 16 fp16/拍 | 4 级树 + 2 拍 | 行内 16 路 fp32 累加/比较（`ceil(cols/16)` 拍）+ 16→1 四级树；逐行独立；NaN 优先、`+0 > -0`、并列取最小索引；`ARGMAX` 写 4B `u32` 索引 |

---

## 4. 性能计数器（模拟器与 RTL 同名）

`--mode=arch` 和 RTL 顶层实现同一组 64 位只读计数器，方便定位瓶颈和核对周期误差：

| 计数器 | 含义 |
| --- | --- |
| `perf_total_cycles` | 启动到最后一条指令与 DDR 写回完成的总周期数 |
| `perf_dma_busy_cycles` | DMA 引擎工作拍数 |
| `perf_mte_busy_cycles` | MTE / Fixpipe 工作拍数 |
| `perf_cube_busy_cycles` | Cube 工作拍数 |
| `perf_vec_busy_cycles` | VU 工作拍数 |
| `perf_ub_bank_stall_cycles` | UB bank 冲突停顿拍数 |
| `perf_ddr_stall_cycles` | DDR 首字延迟、在飞满或翻页造成的停顿拍数 |
| `perf_sync_stall_cycles` | `SYNC` / `WAIT_EVENT` 空等拍数 |
| `perf_dma_bytes_useful` / `perf_dma_bytes_burst` | 有效搬运字节 vs 16B 突发实际计费字节 |
| `perf_mac_active_ops` / `perf_mac_total_slots` | 有效 MAC 次数 vs 阵列总槽位（衡量 M/N 未对齐浪费） |

---

## 5. RTL 编码与验证规范

### 5.1 编写约束

1. **只用可综合 SystemVerilog 子集**：设计目录下不用 `initial`（ROM 表初始化除外）、`#delay`、`$display`、`real`、动态数组、变长循环；组合逻辑用 `always_comb` 并在开头给默认值防止 Latch；时序逻辑统一用 `always_ff @(posedge clk)` + 同步低有效复位 `rst_n`。
2. **不做假单拍、不绕过存储端口**：浮点运算、查表插值、归约树按 §3 的流水级数打拍；所有存储访问走对应接口与仲裁器，不直接跨模块偷读数组。
3. **统一握手**：跨模块一律用 `valid/ready`，`valid` 不组合依赖 `ready`；长反压链路插 skid buffer（复用 `rtl/pip/pipe_slice.sv`）。
4. **参数单一来源**：地址、bank 数、opcode 和描述符偏移统一放在 `rtl/common/eclipse_pkg.sv`，并在 `runtime/include/eclipse_isa.h` 里用 C++ `static_assert(sizeof/offsetof)` 锁死一致。
5. **目录布局**：
   ```text
   rtl/
     common/   eclipse_pkg.sv, skid_buf.sv, sync_fifo.sv, fp_units/
     mem/      ub_banked.sv, ub_xbar.sv, l0_buf.sv, l0c_acc.sv
     ctrl/     sequencer.sv, scalar_rf.sv, event_sync.sv
     dma/      dma_engine.sv, mte_fixpipe.sv
     cube/     mac_pe.sv, cube_array.sv, cube_ctrl.sv
     vec/      ewise_unit.sv, sfu_unit.sv, reduce_unit.sv, vec_top.sv
     top/      eclipse_npu_top.sv, perf_counters.sv
     tb/       common/（DDR 行为模型 + CModel/.easm 桥）, 各子系统 TB, top TB
   ```

### 5.2 每个模块必须过的四项检查

1. **静态检查**：`verilator --lint-only -Wall -Werror-LATCH -Werror-WIDTH -Werror-MULTIDRIVEN --assert`，0 warning、0 latch，对齐/越界/FIFO 溢出断言全程打开。
2. **综合检查**：用 `yosys` 综合，确认无报错并查看 LUT/FF 数量和最长组合逻辑级数，防止把整块大运算塞进单拍。
3. **功能对拍**：同一份 `.easm` 同时喂给 C++ 模拟器和 Verilator，在指令 / `SYNC` 边界比对片上缓存和 DDR 数据，复用现有 `check-golden`、34 个 `check-accuracy` 和 `check-layer`，遵守 `docs/spec/accuracy.md` 的容差。
4. **压力与周期核对**：DDR 注入 10~80 拍随机延迟和随机反压，确认 0 死锁且结果逐位一致；Verilator 状态机/行覆盖率 ≥ 90%；RTL 与 `--mode=arch` 模拟器的性能计数器误差 ≤ 5%，差异能解释清楚。

### 5.3 Qwen2.5-0.5B 的验证分工

- **RTL**：跑通全部 ISA 指令、34 个算子 e2e，以及 Qwen2.5-0.5B 完整单层（Attention + SwiGLU MLP，prefill + decode）。
- **C++ 架构模拟器（`--mode=arch`）**：在单层上和 RTL 对齐周期误差后，跑通完整 24 层 Qwen2.5-0.5B（prefill 128 + decode 16），输出全模型时间账和优化对比。
