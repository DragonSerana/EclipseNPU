# EclipseNPU 硬件微架构规格（v1.0）

> 本文档定义 EclipseNPU 的物理微架构，作为 **CModel（`--mode=arch`）** 与 **RTL 全功能实现** 的唯一硬件真相。
> 架构范式参考工业界 NPU（昇腾 DaVinci / Google TPU）：**极简 Scalar 控制 + TU 矩阵 + VU 向量 + 分层片上存储（UB + L0A/L0B/L0C）+ DMA + 细粒度 Event Flag 同步**，同时向下 100% 兼容 ISA v0.2 的扁平 UB 指令流。

---

## 1. 顶层结构与设计取舍

```text
                      Host (写入指令流、Descriptor、权重到 DDR)
                                         │
                                         ▼
                  ┌─────────────────────────────────────────────┐
                  │           DDR Behavioral Model              │
                  │   2GB, 16B Burst, 32B/cycle 半双工共享总线   │
                  │   读延迟 40 拍 / 写延迟 20 拍, Outstanding=16 │
                  └─────────┬─────────────────────────┬─────────┘
                            │ Fetch (8B/req, I-Buf)   │ Data (32B/cycle)
                            ▼                         ▼
            ┌───────────────────────────┐     ┌──────────────┐
            │  Scalar Frontend/Sequencer│     │  DMA Engine  │
            │  16×32b 标量寄存器 s0..s15 │     │  2D Stride   │
            │  Loop/偏移地址 + 解码发射  │     │  Load/Store  │
            │  Event Flags E0..E7 / SYNC│     └──────┬───────┘
            └───┬──────┬──────┬──────┬──┘            │ 32B/cycle
          DMA_Q │MTE_Q │CUBE_Q│ VEC_Q│               ▼
                │      │      │      │   ┌───────────────────────────────┐
                │      │      │      │   │  UB (Unified Buffer, 512KB)   │
                │      │      │      │   │  32 Banks × 16KB, 4B/Bank, 1RW│
                │      │      │      │   │  读延迟 1 拍, 固定优先级仲裁    │
                │      │      │      │   └──┬───────────┬─────────────┬──┘
                │      │      │      │      │           │             │
                │      │      │      │      │ 64B/cycle │ 64B/cycle R │ 32B/cycle W
                │      │      │      │      ▼           ▼             ▲
                │      ▼      │      │ ┌──────────┐  ┌────────────────┴──────────┐
                │  ┌──────────┴──┐   │ │ MTE/Fixp │  │  VU (Vector / SFU / Red)  │
                │  │ Local Mover │◄──┼─┤ UB↔L0A/B │  │  EWISE:  16 fp16/cycle    │
                │  │ 16×16 转置  │   │ │ L0C→UB   │  │  SFU:     8 fp16/cycle    │
                │  │ fp32→fp16   │   │ └────┬─────┘  │  REDUCE: 16→1 fp32 Tree   │
                │  └──────┬──────┘   │      │        │  内置 256B 广播缓存        │
                │         │          │      │        └───────────────────────────┘
                │         ▼          │      ▼
                │  ┌─────────────┐ ┌──────────────┐
                │  │ L0A (64KB)  │ │ L0B (64KB)   │
                │  │ 16 Bank×4KB │ │ 16 Bank×4KB  │
                │  │ 32B/cycle   │ │ 32B/cycle    │
                │  └──────┬──────┘ └──────┬───────┘
                │         └───────┬───────┘
                │                 ▼
                │  ┌──────────────────────────────┐
                │  │  TU / Cube Engine (16×16 OS) │
                │  │  256 fp16 MAC/cycle (fp32acc)│
                │  └──────────────┬───────────────┘
                │                 │ 64B/cycle (fp32)
                │                 ▼
                │  ┌──────────────────────────────┐
                │  │   L0C / ACC (64KB, fp32)     │
                │  │   16,384 × fp32 (128×128)    │
                │  └──────────────────────────────┘
```

### 与业内架构的对照及取舍

| 维度 | EclipseNPU v1.0 | 昇腾 DaVinci | Google TPU | NVIDIA GPU |
| --- | --- | --- | --- | --- |
| **标量控制** | 极简 Scalar Sequencer（16 寄存器 + Loop/偏移） | Scalar Core | Scalar Unit | Warp 调度 + 整数 ALU |
| **矩阵引擎 (TU)** | 16×16 OS，256 MAC/cycle，接独立 L0C fp32 | Cube 16×16 + L0C fp32 | MXU + Accumulator | Tensor Core + fp32 RF |
| **向量引擎 (VU)** | 16 lane EWISE / 8 lane SFU / 16→1 Reduce | Vector Core（远小于 Cube） | VPU（远小于 MXU） | SIMT CUDA Core + SFU |
| **片上存储** | 512KB UB + 64KB L0A + 64KB L0B + 64KB L0C（总 704KB） | UB + L1 + L0A/L0B/L0C | VMEM + Accumulator | Shared Mem + RF + Cache |
| **同步原语** | 8 个跨引擎 Event Flag（`E0..E7`）+ 全局 `SYNC` | Event Flag（`SET/WAIT_FLAG`） | 显式指令依赖 | `mbarrier` + 异步组 |

关键取舍：
1. **极简 Scalar，不上完整 RISC-V**：解决 Qwen Decode 跨 `pos` 复用指令流与 tiling 循环展开问题，同时避免通用 CPU 的验证负担。
2. **VU 并行度远低于 TU（16:1 / 32:1）**：修正旧 `eclipse_isa.h` 中 `ELEM_PER_CYCLE=128` 导致片上需要 768B/cycle 带宽的物理失衡。
3. **UB + L0A/L0B/L0C 分层，不做硬件 Cache**：NPU 的核心特征是软件显式管理 Scratchpad；把 Cube 的读写隔离到 L0A/L0B/L0C，解决多引擎争抢同一 Crossbar 和大 K 分块 fp16 写回舍入误差。
4. **向下 100% 兼容 v0.2 扁平 UB**：现有 v0.2 指令（H1 golden、34 个 e2e、H3.5 单层）全部落在 UB `0x1000_0000 - 0x1007_FFFF`（512KB）内。当 `MATMUL` 操作数地址位于 UB 时走兼容通路（经由 UB Crossbar 访存并写回 fp16），不破坏任何存量测试，且可直接对比“扁平 UB 有冲突”和“L0 分层无冲突”的真实周期差。

---

## 2. 统一地址空间与存储层次

全芯片 32 位字节寻址、小端序。所有区域基址与容量冻结如下：

| 区域 | 地址区间 | 容量 | 物理组织 | 数据类型与用途 |
| --- | --- | --- | --- | --- |
| **UB** | `0x1000_0000 - 0x1007_FFFF` | 512 KB | 32 Banks × 16KB，4B/Bank，1RW，读延迟 1 拍 | 通用片上缓冲：DMA 落脚点、VU 读写区、v0.2 兼容区 |
| **L0A** | `0x1008_0000 - 0x1008_FFFF` | 64 KB | 16 Banks × 4KB，2B/Bank，1R1W | Cube 左矩阵（A）专用输入缓冲，32B/cycle 无冲突供数 |
| **L0B** | `0x1009_0000 - 0x1009_FFFF` | 64 KB | 16 Banks × 4KB，2B/Bank，1R1W | Cube 右矩阵（B）专用输入缓冲，32B/cycle 无冲突供数 |
| **L0C (ACC)** | `0x100A_0000 - 0x100A_FFFF` | 64 KB | 16 Banks × 4KB，4B/Bank，1R1W | Cube 专用 **fp32** 累加区（16,384 个 fp32，可存 128×128 或双缓冲 2×64×128） |
| **DDR CmdQ** | `0x4000_0000 - 0x4000_FFFF` | 64 KB | 外部 DDR 低 64KB | Host 写入的指令队列与 Descriptor |
| **DDR Data** | `0x4001_0000 - 0xBFFF_FFFF` | ~2 GB | 外部 DDR 数据区 | 模型权重（Qwen2.5-0.5B fp16 约 1.14GB）、激活、KV Cache |

总片上 SRAM = `512 + 64 + 64 + 64 = 704 KB`。

### UB Bank 映射与仲裁规则

- 字交织映射：`bank_id = (addr >> 2) & 0x1F`，`bank_offset = (addr >> 7)`。
- 固定优先级仲裁：**`DMA > MTE/Cube > VU`**。
- 若同一拍有 `k` 个请求落在同一 Bank，每拍仅服务 1 个，其余请求停顿并反压，累加 `k - 1` 拍到 `perf_ub_bank_stall_cycles`。

---

## 3. 五大子系统微架构规格

### 3.1 Scalar Frontend / Sequencer

- **取指与解码**：
  - 从 DDR `0x4000_0000` 按序取 8B 指令 `(opcode, descPtr)` 并读取对应 Descriptor。
  - 内置 `256 B` 指令预取缓冲（I-Buffer），顺序取指隐藏 DDR 延迟；冷启动或跳转未命中时付一次 DDR 读延迟。
- **极简标量单元（v0.3）**：
  - 16 个 32 位标量寄存器 `s0..s15`（`s0` 恒为 0）。Host 可在运行前写入初始标量（如 Decode 当前 token 位置 `pos`）。
  - 最小指令集：`S_MOVI`、`S_ADDI`、`S_MULI`、`S_ADD`、`S_BNE` / `S_LOOP`；允许 DMA/MTE 描述符的 DDR/SRAM 地址按 `base + s[reg]` 计算动态偏移。
  - 标量指令在前端单拍执行，不进后端引擎队列。
- **四条独立发射队列**：
  - `DMA_Q`（深 4）、`MTE_Q`（深 4）、`CUBE_Q`（深 4）、`VEC_Q`（深 4）。
  - 同队列内严格按序；不同队列之间并发执行。
- **Event Flag 同步机制**：
  - 8 个硬件事件标志 `event[0..7]`。
  - `SET_EVENT(engine, id)`：插在对应引擎队列尾部，该引擎前面全部指令完成后置位 `event[id]`。
  - `WAIT_EVENT(engine, id)`：阻塞等待方引擎队列直到 `event[id] == 1`，清零后放行，不阻塞其他引擎。
  - `SYNC`（v0.2 保留）：全机屏障，暂停发射直到 4 条队列全空且所有 DDR 写响应返回。
  - 硬件不做自动地址相关检测（RAW/WAR/WAW 由编译器插 `SET_EVENT/WAIT_EVENT` 或 `SYNC` 保证）；仿真期用断言检测竞争。

### 3.2 DMA Engine

- **数据通路**：DDR ↔ UB，或 DDR → L0A/L0B 直接加载权重。共享半双工 DDR 总线 `32 B/cycle`（单拍最多 2 个 16B Burst）。
- **DDR 约束**：
  - 最小计费突发粒度 `16 B`；未对齐或行尾不足 16B 仍按完整 16B Burst 计费。
  - 访问延迟：`L_ddr_read = 40 cycles`，`L_ddr_write = 20 cycles`（验证期支持 10~80 拍随机抖动）。
  - 最大在飞请求：`Outstanding = 16`（读/写各 16）。
  - 跨 4KB Page 行缓冲惩罚：`T_row_miss = 12 cycles`（可配置开关）。
- **2D Stride AGU**：按 `(rows, cols, srcStride, dstStride)` 生成请求，单拍允许跨行无气泡；起始地址强制 16B 对齐。

### 3.3 MTE / Fixpipe（片上搬运与格式变换）

- **带宽**：`64 B/cycle`（32 fp16/cycle 或 16 fp32/cycle），纯片上通路，不占 DDR 总线。
- **功能**：
  - `MTE_LOAD`（UB → L0A/L0B）：支持 2D 切片搬运与随路 **16×16 块转置**（消除 `Q@K^T` 列读 Bank 冲突）。
  - `FIXPIPE_STORE`（L0C fp32 → UB fp16）：执行 IEEE 754 **RNE `fp32 → fp16`** 舍入写回，可选随路融合 bias / ReLU。

### 3.4 TU / Cube Engine（16×16 Output-Stationary）

- **阵列与吞吐**：`16 × 16 = 256` PE，每 PE 持 1 个 fp32 累加器；每拍读 16 个 A（32B）+ 16 个 B（32B）= 64B，完成 256 次 `fp16 × fp16 + fp32`。
- **二维切块与单块周期构成**：
  - 硬件按 `16×16` 遍历指令 `(M, N, K)`，共 `ceil(M/16) × ceil(N/16)` 个输出子块。
  - 每个子块周期：`[accumulate 预加载] + K + D_mac(6 拍) + [写回排空] + [UB Bank 冲突停顿]`。
    - L0A/L0B/L0C 模式：预加载 16 拍（fp32，64B/cycle），主循环无 Bank 冲突，写回 L0C 16 拍（初版子块间写回串行）。
    - UB 兼容模式：预加载 8 拍（fp16），主循环按真实 UB 地址计 Bank 冲突，写回 UB 8 拍（32B/cycle）。
- **Wave Quantization**：`M` 或 `N` 非 16 倍数时屏蔽越界 PE 写使能，**不省拍数**。Decode `M=1` 时有效 PE 占比仅 `1/16`（6.25%）。
- **数值规则**：`fp16 × fp16` 在 fp32 内无损，块内按 `k = 0..K-1` 顺序做 fp32 RNE 累加；L0C 模式跨 K 块零 fp16 中间舍入，UB 模式每次写回舍入一次 fp16。

### 3.5 VU / Vector + SFU + Reduce Engine

VU 共用一组 UB 读写口（读口最大 64B/cycle，写口最大 32B/cycle），单拍只执行一条向量指令。

| 子单元 | 支持操作 | 物理吞吐 | 流水深度 | 硬件实现与数值规则 |
| --- | --- | --- | --- | --- |
| **EWISE ALU** | `ADD / SUB / MUL` | **16 fp16/cycle** | 4 拍 | 读 16 lhs + 16 rhs（64B），写 16 dst（32B）；fp32 运算 + RNE 写回 fp16 |
| **广播缓存** | `rhsBlk / rhsStride` | 0 额外 UB 读 | 按块长预加载 | 内置 **256B（128 fp16）RHS 缓存**，行/列广播与 RoPE 块重复不重复抢 UB Bank |
| **EWISE DIV** | `DIV` | **8 fp16/cycle** | 10 拍 | 复用 SFU `rcp(rhs)`（LUT + 1 次牛顿）再乘 `lhs` |
| **ACT RELU** | `RELU` | **16 fp16/cycle** | 2 拍 | 符号位清零，受 UB 32B/cycle 写口限制 |
| **SFU EXP** | `EXP` | **8 fp16/cycle** | 8 拍 | `2^n · 2^f`，64 项 ROM LUT + 线性插值，正规域 ≤ 1 ulp，溢出出 `inf` |
| **SFU RSQRT** | `RSQRT` | **8 fp16/cycle** | 10 拍 | 64 项 ROM LUT + 线性插值 + 1 次牛顿迭代，正规域 0 ulp |
| **SFU SILU** | `SILU` | **8 fp16/cycle** | 16 拍 | 复用 EXP + `1 + exp(-x)` + RCP + 乘法，正规域 ≤ 1 ulp |
| **REDUCE** | `MAX / SUM / SQUARE_SUM / ARGMAX` | **16 fp16/cycle** | 4 级树 + 2 拍 | 行内 16 路 fp32 累加/比较（`ceil(cols/16)` 拍）+ 16→1 四级树（4 拍）；每行独立；NaN 获胜、`+0 > -0`、tie 取最小索引；`ARGMAX` 写 4B `u32` 索引 |

---

## 4. 硬件性能计数器契约（CModel 与 RTL 同名对齐）

CModel（`--mode=arch`）与 RTL 顶层必须实现以下 9 组 64 位只读计数器：

| 计数器名 | 含义 |
| --- | --- |
| `perf_total_cycles` | 启动到最后一条指令与 DDR 写回完成的总周期数 |
| `perf_dma_busy_cycles` | DMA 引擎活跃拍数 |
| `perf_mte_busy_cycles` | MTE / Fixpipe 活跃拍数 |
| `perf_cube_busy_cycles` | Cube 引擎活跃拍数 |
| `perf_vec_busy_cycles` | VU（EWISE / SFU / REDUCE）活跃拍数 |
| `perf_ub_bank_stall_cycles` | UB Bank 冲突停顿拍数 |
| `perf_ddr_stall_cycles` | DDR 首字延迟、Outstanding 满或 Row Miss 停顿拍数 |
| `perf_sync_stall_cycles` | `SYNC` / `WAIT_EVENT` 同步空等拍数 |
| `perf_dma_bytes_useful` / `perf_dma_bytes_burst` | 有效搬运字节 vs 16B Burst 实际计费字节（对齐浪费率） |
| `perf_mac_active_ops` / `perf_mac_total_slots` | 有效 MAC 数 vs 阵列总槽位数（Wave Quantization 浪费率） |

---

## 5. Qwen2.5-0.5B 硬件瓶颈与算子映射

Qwen2.5-0.5B 超参：`hidden=896`、`intermediate=4864`、`14 Q / 2 KV`（GQA 7:1）、`head_dim=64`、`24 layers`、`vocab=151936`。

| Qwen 算子 | 撞上的硬件约束 | 算子/编译器优化方向 |
| --- | --- | --- |
| **RMSNorm** | VU 宽度仅 16 lane，SFU RSQRT 仅 8 lane；需驻留 `x/gamma/y` | `SQUARE_SUM` 融进 Reduce 省掉 `x²`；行/列广播吃本地 256B 缓存 |
| **QKV / O / MLP 投影** | 大 K 拆碎增加 Cube Fill/Drain 与写回；DDR 权重带宽受限 | 尽量做大 `tileK`；数据入 L0A/L0B、累加留 L0C(fp32)；用 Event Flag 做 DMA∥Cube 双缓冲 |
| **RoPE** | `cos/sin` 跨头重复读 | 用 `rhsBlk=32, rhsStride=32` 命中 VU 广播缓存；Decode `pos` 走标量寄存器偏移 |
| **GQA Attention** | `Q@K^T` `transB=1` 在 UB 列读会撞 16 路 Bank 冲突；`S/P` 落 DDR 浪费带宽 | MTE 搬 `K` 入 L0B 时做 16×16 转置消冲突；单头 `S/P` 留驻 UB 融合 |
| **SwiGLU (`4864`)** | 中间 tile 单块可达 152KB，UB 易碎片化；SiLU 走 8 lane SFU 慢 | Free-list 碎片合并 + N 维合理切分以腾出双缓冲空间 |
| **Decode (`M=1`) & `lm_head`** | 16×16 阵列利用率仅 6.25%；`vocab=151936` 纯 DDR 权重受限 | 标量寄存器单份内核跨 `pos` 复用；N 维流式双缓冲 + `ARGMAX` u32 跨块归约 |
