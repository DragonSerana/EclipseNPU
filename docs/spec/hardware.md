# EclipseNPU 硬件设计规格（v0.3 / RTL 目标）

> 这份文档定义 EclipseNPU v0.3 的硬件结构和 RTL 实现规范，作为 **C++ 架构模拟器** 和 **SystemVerilog RTL** 的共同依据。
>
> **干净切换，不背 v0.2 兼容包袱**：阶段 1（v0.2 上跑通完整 24 层 Qwen2.5-0.5B）通过 `git tag v0.2-qwen-e2e` 永久存档。v0.3 统一采用 **定长 32 字节指令包** 与 **纯净 `UB → MTE → L0 → Cube → Fixpipe → UB` 单通路**，不在硬件和模拟器里保留任何旧 `UB` 兼容分支。

---

## 1. 整体结构

核心思路：前端 `Scalar Frontend / Sequencer` 顺序取 32B 定长指令并叠加基址偏移，后端分 **DMA、MTE / Fixpipe、TU / Cube、VU** 四个执行引擎异步并行；片上用软件显式管理的 Scratchpad（`UB + L0A/L0B/L0C`），不做硬件 Cache。`UB` 只接 `DMA / MTE / VU`，`Cube` 只接 `L0A / L0B / L0C`。

```text
                      Host（把 32B 指令流、权重写进 DDR，并配置 base[0..7]）
                                         │
                                         ▼
                  ┌─────────────────────────────────────────────┐
                  │               DDR 行为模型                  │
                  │   2GB，16B 突发，32B/拍 半双工共享总线       │
                  │   读延迟 40 拍 / 写延迟 20 拍，最多 16 个在飞│
                  └─────────┬─────────────────────────┬─────────┘
                            │ 顺序取指（32B/拍，256B I-Buf）│ 数据（32B/拍）
                            ▼                         ▼
            ┌───────────────────────────┐     ┌──────────────┐
            │ Scalar Frontend/Sequencer │     │   DMA 引擎   │
            │ 8×32b 基址寄存器 base[0..7]│     │  2D Stride   │
            │ 解码 + 地址叠加锁存（无分支）│     │  按字节搬运  │
            │ 事件同步 e0..e7 / SYNC    │     └──────┬───────┘
            └───┬──────┬──────┬──────┬──┘            │ 32B/拍
          DMA_Q │MTE_Q │CUBE_Q│ VEC_Q│               ▼
                │      │      │      │   ┌───────────────────────────────┐
                │      │      │      │   │  UB (Unified Buffer, 512 KB)  │
                │      │      │      │   │  32 Bank × 16KB，4B/Bank，1RW │
                │      │      │      │   │  3 端口固定优先级: DMA>MTE>VU │
                │      │      │      │   └──┬───────────┬─────────────┬──┘
                │      │      │      │      │           │             │
                │      │      │      │      │ 64B/拍    │ 读 64B/拍    │ 写 32B/拍
                │      │      │      │      ▼           ▼             ▲
                │      ▼      │      │ ┌──────────┐  ┌────────────────┴──────────┐
                │  ┌──────────┴──┐   │ │MTE/Fixp  │  │  VU (Vector / SFU / Red)  │
                │  │  ND→16×16   │◄──┼─┤UB→L0A/B  │  │ EWISE：16 fp16 / 8 fp32/拍│
                │  │  分形重排   │   │ │L0C→UB    │  │ SFU：  8 fp16 / 4 fp32/拍 │
                │  │ fp32→fp16/32│   │ └────┬─────┘  │ REDUCE：16→1 fp32 树      │
                │  └──────┬──────┘   │      │        │ 内置 256B 广播缓存 + CAST │
                │         │          │      │        └───────────────────────────┘
                │         ▼          │      ▼
                │  ┌─────────────┐ ┌──────────────┐
                │  │ L0A (64KB)  │ │ L0B (64KB)   │
                │  │16×16 列连续 │ │16×16 行连续  │
                │  │32B/拍 无冲突│ │32B/拍 无冲突 │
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

### 几个关键设计取舍

1. **为什么砍掉 `UB` 兼容通路，只保留纯净 `L0A / L0B / L0C` 单通路**：
   `Cube` 直接碰 `UB` 会让 `ub_xbar` 多挂一个大端口、`cube_ctrl` 状态机翻倍，而且读 A/B 共用 `UB` 必然互撞。砍掉兼容后，`UB` 只接 `DMA / MTE / VU`，`Cube` 只接 `L0A / L0B / L0C`，数据流与昇腾 DaVinci 一致，RTL 清爽得多。
2. **为什么采用定长 32 字节指令包（取消 `8B opcode + descPtr`）**：
   每条指令的全部参数都放得进 32B，刚好匹配 DDR 总线 1 拍宽度（`32B/拍`），256B I-Buffer 刚好装 8 条完整指令。取消 `descPtr` 后彻底消灭“取指 → 再去 DDR 跳读描述符”的二次依赖访存，前端取指逻辑大幅简化，`.easm` 也去掉了 `desc=0x...`。
3. **为什么 `L0A / L0B` 采用 `16×16` 分形排布（类似 `ND → NZ/zZ` / `BM1N1M0N0`）**：
   如果 `L0A` 里仍存普通行主序 `[M, K]`，`Cube` 按列读 `A[0..15, k]` 依然 16 路冲突。把 `L0A` 排成 `[M/16, K/16, K0=16, M0=16]`（块内列连续）、`L0B` 排成 `[K/16, N/16, K0=16, N0=16]`（块内行连续），每拍读的 16 个数正好是紧挨着的 32B，横跨 16 个 Bank，彻底 0 冲突；同时 `L0C` 独立做 fp32 累加，消除了大 K 分块写回 fp16 的舍入误差。
4. **为什么 `Cube` 保持 `fp16`，`VU` 与 `FIXPIPE_STORE` 支持 `fp32` 混合精度**：
   阶段 1 已用真实 Qwen2.5-0.5B 权重验证：`RMS_SCALE = 1/16` 在 `fp16` 下即可稳住巨激活，权重体积 942.66 MiB 刚好放进 960 MiB 权重区，因此 `Cube` 暂不需要上 `bf16`。同时给 `VU` 和 `FIXPIPE_STORE` 加 `fp32` 模式 + `CAST`（`UB` 是无类型字节存储、`VU` 内部本来就是 fp32，几乎零新增算术单元），彻底消除 RMSNorm / Softmax / SiLU / 残差链的溢出风险。`dtype` 字段同时预留 `bf16` 与 `int8` 编码。
5. **为什么前端只做 8 个基址寄存器，不做硬件分支跳转**：
   Decode 跨 `pos` 复用同一份 `.easm` 只需要动态叠加 KV Cache / RoPE 偏移。用 Host 配置的 8 个只读基址寄存器 `base[0..7]` 就能解决，不用在硬件里写 `PC` 跳转、标量 ALU 和 I-Buffer 分支冲刷。
6. **为什么 SFU 只保留 `EXP / RSQRT / RCP`，不把 `SILU` 焊死进硬件**：
   只提供正交底层数学原语：`EXP` 用「范围归约 + 64 项分段线性 LUT」，`RSQRT / RCP` 补 1 次牛顿迭代；`SILU(x) = x / (1 + exp(-x))` 由编译器用 `VU` 原语在 `UB` 内拼接。

---

## 2. 地址空间与片上存储

全芯片 32 位字节寻址、小端序。片上总容量 `512 + 64 + 64 + 64 = 704 KB`。DDR 4 分区与 `runtime/include/eclipse_isa.h` 完全一致：

| 区域 | 地址范围 | 容量 | 组织方式 | 用途 |
| --- | --- | --- | --- | --- |
| **UB** | `0x1000_0000 - 0x1007_FFFF` | 512 KB | 32 Bank × 16KB，4B/Bank，1RW，读延迟 1 拍 | 通用无类型片上缓存：DMA 落脚点、`VU` 读写（fp16/fp32/u32） |
| **L0A** | `0x1008_0000 - 0x1008_FFFF` | 64 KB | 16 Bank × 4KB，2B/Bank，1R1W | `Cube` 左矩阵（A）专用缓存，16×16 块内列连续，32B/拍 无冲突 |
| **L0B** | `0x1009_0000 - 0x1009_FFFF` | 64 KB | 16 Bank × 4KB，2B/Bank，1R1W | `Cube` 右矩阵（B）专用缓存，16×16 块内行连续，32B/拍 无冲突 |
| **L0C (ACC)** | `0x100A_0000 - 0x100A_FFFF` | 64 KB | 16 Bank × 4KB，4B/Bank，1R1W | `Cube` 专用 fp32 累加区（16,384 个 fp32，可放 128×128 或双缓冲 2×64×128） |
| **DDR CMD** | `0x4000_0000 - 0x40FF_FFFF` | 16 MiB | 外部 DDR 命令区 | 定长 32B 指令流（最多 524,288 条，足够容纳完整 24 层 Qwen） |
| **DDR WEIGHT** | `0x4100_0000 - 0x7CFF_FFFF` | 960 MiB | 外部 DDR 权重常驻区 | 模型权重（Qwen2.5-0.5B `weights.bin` 实测 942.66 MiB，`tie_word_embeddings=true`） |
| **DDR KV** | `0x7D00_0000 - 0x7FFF_FFFF` | 48 MiB | 外部 DDR KV Cache 区 | 24 层固定 `cacheK / cacheV` 槽位 |
| **DDR ACT** | `0x8000_0000 - 0xBFFF_FFFF` | 1 GiB | 外部 DDR 激活与工作区（4KB 对齐） | 输入输出激活与临时缓冲 |

### UB 的 Bank 映射与仲裁

- 字交织映射：`bank_id = (addr >> 2) & 0x1F`，`bank_offset = addr >> 7`。
- 3 端口固定优先级：**`DMA > MTE > VU`**（`ub_xbar` 上不再挂 `Cube` 端口）。
- 同一拍有 `k` 个请求撞到同一个 bank 时，只放行优先级最高的 1 个，其余反压等待，并把 `k - 1` 计入 `perf_ub_bank_stall_cycles`。

### L0A / L0B 的 16×16 分形排布（`ND → NZ/zZ`）

- **`L0A`（块内列连续）**：逻辑块 `[M, K]` 按 `16×16` 切块，存储序为 `[M/16, K/16, K0=16, M0=16]`。每拍 `Cube` 读同一列 `A[m0..m0+15, k]` 是物理连续 32B，横跨 Bank 0~15，0 冲突。
- **`L0B`（块内行连续）**：逻辑块 `[K, N]` 按 `16×16` 切块，存储序为 `[K/16, N/16, K0=16, N0=16]`。每拍 `Cube` 读同一行 `B[k, n0..n0+15]` 是物理连续 32B，横跨 Bank 0~15，0 冲突。
- **排布转换归属**：从 `UB` 进 `L0A/L0B` 时由 `MTE_LOAD` 随路重排（`transB=1` 时顺带转置）；若 `DMA` 直接从 DDR 加载权重进 `L0B`，由 `convert_weights.py` 提前按 `N16` 分块排好。

---

## 3. 五个硬件子系统

### 3.1 Scalar Frontend / Sequencer

- **定长 32B 取指与解码**：从 `DDR_CMD_BASE`（`0x4000_0000`）顺序读取定长 32 字节指令包（1 拍刚好读 1 条，无二次指针跳读）；内置 256B I-Buffer（容 8 条完整指令）隐藏 DDR 读延迟，无分支跳转，无流水冲刷。
- **基址偏移寄存器**：8 个 32 位只读基址寄存器 `base[0..7]`（`base[0]` 恒为 0）。Host 在启动每步 Decode 前更新对应偏移（如 KV Cache 行偏移、RoPE 位置偏移）。DMA / MTE 指令携带 3-bit `baseRegId`，前端**在发射进后端队列那一拍**算完 `addr + base[baseRegId]` 并锁存，后端直接拿最终地址执行。
- **四条发射队列**：`DMA_Q`、`MTE_Q`、`CUBE_Q`、`VEC_Q`，每条深度 4。同队列内按序执行，不同队列间默认异步并发。
- **同步机制**：
  - 8 个事件槽 `e0..e7`：`SET_EVENT(engine, id)` 插在对应引擎队尾，等前面指令全做完置 1；`WAIT_EVENT(engine, id)` 阻塞等待方队列直到置 1 并清零，不影响其他队列。
  - `SYNC` 作为全机屏障，清空 4 条队列并等所有 DDR 写返回。
  - 硬件不做自动地址冲突检测，RAW/WAR/WAW 由编译器插同步保证，仿真时开断言抓竞争。

### 3.2 DMA 引擎

- **通路**：`DDR ↔ UB`，或 `DDR → L0A / L0B` 直接加载已预排好的权重。共享半双工 DDR 总线，带宽 `32 B/拍`（最多 2 个 16B 突发）。
- **DDR 行为模型**：
  - 最小突发粒度 16B，未对齐或行尾不足 16B 按完整 16B 计费；
  - 读延迟 40 拍、写延迟 20 拍（压测时支持 10~80 拍随机抖动）；
  - 最大在飞请求 16 个（读/写各 16）；可选 4KB 翻页惩罚 12 拍。
- **2D 地址生成（纯按字节计量）**：DMA 只认字节宽度 `(rows, rowBytes, srcStride, dstStride)`，不再有 `cols` 或 `cols=2*count` 的写法；跨行无气泡，起始地址要求 16B 对齐。
- **统一同步**：所有后端指令入队后默认异步执行，统一用 `SET_EVENT / WAIT_EVENT` 和 `SYNC` 同步，不设 `DMA_LOAD_ASYNC / WAIT`。

### 3.3 MTE / Fixpipe（片上搬运、重排与写回）

- **带宽**：纯片上 `64 B/拍`（32 个 fp16 或 16 个 fp32），不占 DDR 带宽。
- **两条操作**：
  - `MTE_LOAD`（`UB → L0A / L0B`）：2D 切片搬运，把 `UB` 中的行主序 `ND` 重排为 `L0A / L0B` 的 `16×16` 分形格式，并支持随路 **16×16 块转置**（消除 `Q@K^T` 列读冲突）。
  - `FIXPIPE_STORE`（`L0C fp32 → UB`）：支持 `dst_dtype=fp16`（IEEE 754 RNE 舍入写回，可选融合 bias / ReLU）或 `dst_dtype=fp32`（原样写出，直接给 `VU` 做 fp32 RMSNorm / Softmax / 残差）。

### 3.4 TU / Cube（16×16 Output-Stationary）

- **唯一通路**：输入只读 `L0A / L0B`（16×16 分形，0 bank 冲突），累加与输出只接 `L0C`（fp32），不直接访问 `UB`。
- **吞吐**：16×16 = 256 个 PE，每个 PE 持 1 个 fp32 累加器；每拍读 16 个 A（32B）+ 16 个 B（32B）= 64B，做 256 次 `fp16 × fp16 + fp32`。
- **分块与单块周期**：
  - 按 `16×16` 遍历指令给定的 `(M, N, K)`，共 `ceil(M/16) × ceil(N/16)` 个输出子块。
  - 每个子块周期 = `[accumulate 预加载 16 拍 (fp32)] + K + 流水排空(6 拍) + [写回 L0C 16 拍]`，主循环 0 bank 冲突。
- **尾块与带宽墙说明**：`M` 或 `N` 不是 16 倍数时屏蔽越界 PE 写使能，**不省拍数**。Decode 时 `M=1`，有效 PE 只有 1/16（6.25%），且瓶颈在 DDR 权重带宽；后续可在 Roofline 报告里用 Batch Decode（凑满 `M=16`）或 W8A16 量化方向分析，首版硬件不提前加量化电路。
- **数值规则**：`fp16 × fp16` 在 fp32 内精确，`accumulate=1` 时先预加载旧 `L0C` 再按 `k = 0..K-1` 顺序做 fp32 RNE 累加（CModel 同步对齐该顺序），跨 K 块零 fp16 舍入。

### 3.5 VU（Vector / SFU / Reduce / Cast）

共用一组 `UB` 接口（读最大 64B/拍，写最大 32B/拍），同一拍只执行一条向量指令。内部运算一律用 fp32，通过指令 `dtype` 字段同时支持 **`fp16` 与 `fp32` 输入输出**（`fp32` 时每元素 4B，吞吐为 `fp16` 的一半，不新增浮点算术单元）。

| 子单元 | 操作 | 吞吐（fp16 / fp32） | 流水深度 | 实现与数值规则 |
| --- | --- | --- | --- | --- |
| **EWISE ALU** | `ADD / SUB / MUL` | 16 / 8 元素/拍 | 4 拍 | fp32 运算；输出 fp16 时做 RNE，输出 fp32 时原样写回；支持标量立即数模式（免小常量 DMA） |
| **广播缓存** | `rhsBlk / rhsStride` / 立即数 | 0 额外读 | 按块预加载 | 内置 256B RHS 缓存，行/列广播、RoPE 块重复与标量立即数不反复抢 `UB` |
| **EWISE DIV** | `DIV` | 8 / 4 元素/拍 | 10 拍 | 复用 SFU `RCP` 再乘 `lhs` |
| **ACT RELU** | `RELU` | 16 / 8 元素/拍 | 2 拍 | 符号位清零，受 32B/拍写口限制 |
| **SFU EXP** | `EXP` | 8 / 4 元素/拍 | 8 拍 | $e^x = 2^n \cdot 2^f$，64 项 ROM 分段线性 LUT，fp16 正规域 ≤ 1 ulp，溢出出 `inf` |
| **SFU RSQRT / RCP** | `RSQRT / RCP` | 8 / 4 元素/拍 | 10 拍 | 64 项 ROM 分段线性 LUT + 1 次牛顿迭代，fp16 正规域 0 ulp |
| **CAST** | `fp16 ↔ fp32` | 16→8 / 8→16 元素/拍 | 2 拍 | 复用 fp32→fp16 RNE 转换器与 fp16→fp32 解码器，衔接矩阵（16b）与高精度向量（32b） |
| **REDUCE** | `MAX / SUM / SQUARE_SUM / ARGMAX` | 16 / 8 元素/拍 | 4 级树 + 2 拍 | 行内 fp32 累加/比较 + 16→1（或 8→1）归约树；支持输出 fp16/fp32；NaN 优先、`+0 > -0`、并列取最小索引；`ARGMAX` 写 4B `u32` 索引 |

> 注：SFU 只实现 `EXP / RSQRT / RCP` 三个原语，`SILU(x) = x / (1 + exp(-x))` 由编译器用 `VU` 原语在 `UB` 内拼接，不进硬件。

---

## 4. 性能计数器（模拟器与 RTL 同名）

架构模拟器与 RTL 顶层实现同一组 64 位只读计数器，方便定位瓶颈和核对周期误差：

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
4. **参数单一来源**：地址、bank 数、opcode 和 32B 指令包位布局统一放在 `rtl/common/eclipse_pkg.sv`，并在 `runtime/include/eclipse_isa.h` 里用 C++ `static_assert(sizeof/offsetof)` 锁死一致（硬件结构体禁止出现 `bool`，标志位统一用 `uint32_t` 位掩码）。
5. **目录布局**：
   ```text
   rtl/
     common/   eclipse_pkg.sv, skid_buf.sv, sync_fifo.sv, fp_units/
     mem/      ub_banked.sv, ub_xbar.sv, l0_buf.sv, l0c_acc.sv
     ctrl/     sequencer.sv, base_rf.sv, event_sync.sv
     dma/      dma_engine.sv, mte_fixpipe.sv
     cube/     mac_pe.sv, cube_array.sv, cube_ctrl.sv
     vec/      ewise_unit.sv, sfu_unit.sv, reduce_unit.sv, cast_unit.sv, vec_top.sv
     top/      eclipse_npu_top.sv, perf_counters.sv
     tb/       common/（DDR 行为模型 + CModel/.easm 桥）, 各子系统 TB, top TB
   ```

### 5.2 每个模块必须过的四项检查

1. **静态检查**：`verilator --lint-only -Wall -Werror-LATCH -Werror-WIDTH -Werror-MULTIDRIVEN --assert`，0 warning、0 latch，对齐/越界/FIFO 溢出断言全程打开。
2. **综合检查**：用 `yosys` 综合，确认无报错并查看 LUT/FF 数量和最长组合逻辑级数，防止把整块大运算塞进单拍。
3. **功能对拍**：同一份 v0.3 `.easm` 同时喂给 C++ 模拟器和 Verilator，在指令 / `SYNC` 边界比对片上缓存和 DDR 数据，复用迁移后的 `check-golden`、34 个 `check-accuracy` 和 `check-layer` / `check-layer-fused`，遵守 `docs/spec/accuracy.md` 的容差。
4. **压力与周期核对**：DDR 注入 10~80 拍随机延迟和随机反压，确认 0 死锁且结果逐位一致；Verilator 状态机/行覆盖率 ≥ 90%；RTL 与架构模拟器的性能计数器误差 ≤ 5%，差异能解释清楚。

### 5.3 模拟器分层与 Qwen2.5-0.5B 验证分工

- **干净的 C++ 模拟器分两层（不留旧 v0.2 串行模式）**：
  - **功能层（`CModel::exec`）**：纯算数值不含时序，`accumulate=1` 开头预加载旧 `L0C` 对齐硬件顺序；支持 `-O3` / OpenMP 加速跑完整 24 层 Qwen2.5-0.5B，并保留 `--sfu=lut` 近似开关。
  - **时序层（事件驱动架构模型）**：资源区间与 Bank 冲突解析建模（不做按拍推进全部数据的慢速仿真），抓大头瓶颈（Bank 冲突、四队列重叠、DDR 带宽、尾块利用率）来指导编译器优化；提供 `--no-overlap` 开关用于对比“串行 vs 并发”加速比。
- **验证分工**：
  - **RTL**：跑通全部 v0.3 指令、34 个算子 e2e，以及 Qwen2.5-0.5B 完整单层（prefill + decode）。
  - **C++ 架构模拟器**：在单层上和 RTL 对齐周期误差后，跑通完整 24 层 Qwen2.5-0.5B（prefill 128 + decode 16），输出全模型时间账和优化对比。
