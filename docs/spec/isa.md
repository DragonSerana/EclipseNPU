# EclipseNPU 指令集规格（ISA v0.3）

> 目标模型：Qwen2.5-0.5B（RMSNorm + SwiGLU + GQA + RoPE）。
> 阶段 1 的 v0.2 指令集与 24 层端到端结果已存档于 `git tag v0.2-qwen-e2e`。
> **v0.3 为干净切换版本，不保留任何 v0.2 兼容通路**：取消 `8B (opcode, descPtr)` 二次跳读描述符，改为 **定长 32 字节指令包**；取消旧 `UB` 直连 `Cube`，只保留 **`UB → MTE → L0A/L0B → Cube → L0C → Fixpipe → UB`** 纯净单通路。
> 配套硬件微架构见 `docs/spec/hardware.md`，数值精度合同见 `docs/spec/accuracy.md`。

---

## 1. 架构概览与执行模型

- **全芯片 32 位字节寻址、小端序**，无硬件 Cache，片上存储由编译器显式管理，总计 **704 KB**（`UB 512KB + L0A 64KB + L0B 64KB + L0C 64KB`）。
- **单向定长取指**：`Scalar Frontend / Sequencer` 从 `DDR_CMD`（`0x4000_0000`）顺序取出定长 **32 字节指令包**（匹配 DDR 总线 `32B/拍`，内置 256B I-Buffer 存 8 条完整指令），不做硬件分支跳转。
- **四条异步后端队列**：`DMA_Q`、`MTE_Q`、`CUBE_Q`、`VEC_Q`（每条深度 4）。同队列按序执行，跨队列默认异步并发。
- **显式同步**：硬件不做自动地址冲突检测，所有 RAW / WAR / WAW 依赖由编译器通过 `SET_EVENT / WAIT_EVENT`（8 个硬件事件槽 `e0..e7`）或全机屏障 `SYNC` 保证。
- **基址参数化**：8 个 32 位只读基址寄存器 `base[0..7]`（`base[0]` 恒为 `0`），由 Host 启动前配置，支持 Decode 跨 `pos` 复用同一份指令流。

---

## 2. 地址空间与对齐约定

DDR 静态 4 分区与 `runtime/include/eclipse_isa.h` 完全一致：

| 区域 | 地址范围 | 容量 | 排布与对齐 | 用途 |
| --- | --- | --- | --- | --- |
| **`UB`** | `0x1000_0000 - 0x1007_FFFF` | 512 KB | 32 Bank × 16KB（4B/Bank），行主序 `ND`，16B 对齐 | 通用无类型片上缓存，只接 `DMA / MTE / VU` |
| **`L0A`** | `0x1008_0000 - 0x1008_FFFF` | 64 KB | 16 Bank × 4KB（2B/Bank），16×16 块内列连续，32B 对齐（建议 512B） | `Cube` 左矩阵（A）专用缓存 |
| **`L0B`** | `0x1009_0000 - 0x1009_FFFF` | 64 KB | 16 Bank × 4KB（2B/Bank），16×16 块内行连续，32B 对齐（建议 512B） | `Cube` 右矩阵（B）专用缓存 |
| **`L0C`** | `0x100A_0000 - 0x100A_FFFF` | 64 KB | 16 Bank × 4KB（4B/Bank），16×16 块内行连续（fp32），64B 对齐（建议 1024B） | `Cube` 专用 fp32 累加区（16,384 个 fp32） |
| **`DDR_CMD`** | `0x4000_0000 - 0x40FF_FFFF` | 16 MiB | 32B 对齐 | 定长 32B 指令流（最多 524,288 条） |
| **`DDR_WEIGHT`** | `0x4100_0000 - 0x7CFF_FFFF` | 960 MiB | 4 KiB 对齐 | 模型权重常驻区 |
| **`DDR_KV`** | `0x7D00_0000 - 0x7FFF_FFFF` | 48 MiB | 4 KiB 对齐 | 24 层固定 KV Cache 槽位 |
| **`DDR_ACT`** | `0x8000_0000 - 0xBFFF_FFFF` | 1 GiB | 4 KiB 对齐 | 输入输出激活与临时工作区 |

- **DDR 突发**：最小突发粒度 16B；DMA 起始地址要求 16B 对齐，行尾不足 16B 按完整 16B 突发计费。
- **片上访问边界**：`UB` 内的计算操作数（`ELEMENTWISE_* / RELU / EXP / RSQRT / RCP / REDUCE / CAST`）必须行连续（packed）；只有 `DMA_*`、`MTE_LOAD`、`FIXPIPE_STORE` 支持 2D stride。

---

## 3. 定长 32B 指令包编码

每条指令固定 **32 字节 = 8 × `uint32_t`（`w0..w7`，偏移 `+0x00 .. +0x1F`）**，小端序存储。
**所有硬件/接口结构体禁用 `bool`**，所有标志位统一收口到 `uint32_t flags`；未用字段和保留位必须填 `0`。

### 3.1 基础枚举（`uint32_t`）

- **2-bit `DType`**：
  - `0 = FP16`（2B，带符号 IEEE 754 binary16）
  - `1 = BF16`（2B，预留）
  - `2 = FP32`（4B，带符号 IEEE 754 binary32）
  - `3 = INT8`（1B，预留）
- **引擎 ID `EngineId`**：`0 = DMA`、`1 = MTE`、`2 = CUBE`、`3 = VEC`。
- **事件槽 `eventId`**：`0..7`（对应硬件事件槽 `e0..e7`）。
- **`ReduceKind`**：`0 = MAX`、`1 = SUM`、`2 = SQUARE_SUM`、`3 = ARGMAX`。
- （注：原 `ActKind` 已拆分为独立指令 `RELU / EXP / RSQRT / RCP`；`SILU` 已移除，由编译器用 `VU` 原语在 `UB` 内拼接。）

### 3.2 `uint32_t flags` 位定义（偏移 `+0x04`）

| 位段 | 宽度 | 名称 | 适用指令与语义 |
| --- | --- | --- | --- |
| `[1:0]` | 2b | `SRC_DTYPE` | 主/源数据类型（`0=FP16, 1=BF16, 2=FP32, 3=INT8`）。`FIXPIPE_STORE` 固定填 `2(FP32)`；控制类填 `0` |
| `[3:2]` | 2b | `DST_DTYPE` | 目标数据类型（`FIXPIPE_STORE / CAST / REDUCE` 生效；`ELEMENTWISE_* / RELU / EXP / RSQRT / RCP` 填与 `SRC_DTYPE` 相同或由汇编器补齐；其他填 `0`） |
| `[6:4]` | 3b | `BASE_REG_ID` | 基址寄存器编号 `0..7`（仅 `DMA_LOAD / DMA_STORE / MTE_LOAD / FIXPIPE_STORE` 有效；其他必须为 `0`） |
| `[7]` | 1b | `RSVD_7` | 保留，必须为 `0` |
| `[15:8]` | 8b | `OP_FLAGS` | 指令专用标志位（未定义位置 `0`）：<br>• `MATMUL`：bit 8 = `MM_ACCUMULATE`（`0` 覆盖 `L0C`，`1` 预加载旧 `L0C` 累加）<br>• `MTE_LOAD`：bit 8 = `MTE_TRANSPOSE_16X16`（`0` 常规重排，`1` 随路 16×16 块转置）<br>• `FIXPIPE_STORE`：bit 8 = `FIXPIPE_BIAS_EN`（`1` 在 fp32 下加 `biasAddr`），bit 9 = `FIXPIPE_RELU_EN`（`1` 写回前融合 ReLU），bit 10 = `FIXPIPE_BIAS_FP32`（`0` 表示 `biasAddr` 为 fp16，`1` 表示 fp32，仅 `BIAS_EN=1` 时有效）<br>• `ELEMENTWISE_*`：bit 8 = `EWISE_IMM_EN`（`0` 时 `w4` 为 `rhsAddr`，`1` 时 `w4` 为 fp32 标量立即数位模式） |
| `[31:16]` | 16b | `RSVD_HI` | 保留，必须为 `0` |

### 3.3 Opcode 编号表（偏移 `+0x00`）

高 4 位 `opcode[7:4]` 按执行引擎分组，低 4 位为组内编号：

| 分组 | Opcode | 助记符 | 派发队列 | 简要语义 |
| --- | --- | --- | --- | --- |
| 控制 `0x0x` | `0x00` | `NOP` | Frontend | 空操作（全 0 安全包），1 拍丢弃 |
| | `0x01` | `SYNC` | Frontend | 全机屏障：清空 4 条队列 + 等所有在飞 DDR 写返回 |
| | `0x02` | `SET_EVENT` | `engine` 队列 | 队列前置指令全部完成后置 `e[eventId] = 1` |
| | `0x03` | `WAIT_EVENT` | `engine` 队列 | 队头阻塞至 `e[eventId] == 1` 后清 `0` 放行 |
| | `0x04` | `HALT` | Frontend | 指令流结束（等所有队列与 DDR 写回清空后停机） |
| DMA `0x1x` | `0x10` | `DMA_LOAD` | `DMA_Q` | `DDR → UB / L0A / L0B`（纯按字节 2D 搬运） |
| | `0x11` | `DMA_STORE` | `DMA_Q` | `UB → DDR`（纯按字节 2D 搬运） |
| MTE `0x2x` | `0x20` | `MTE_LOAD` | `MTE_Q` | `UB(ND) → L0A / L0B`（16×16 分形重排，可选 16×16 转置） |
| | `0x21` | `FIXPIPE_STORE` | `MTE_Q` | `L0C(fp32 分形) → UB(ND)`（输出 fp16/fp32，可选融合 bias/ReLU） |
| Cube `0x3x` | `0x30` | `MATMUL` | `CUBE_Q` | `L0A × L0B → L0C`（16×16 OS，fp16 乘 + fp32 累加） |
| VU `0x4x` | `0x40` | `ELEMENTWISE_ADD` | `VEC_Q` | `UB` 逐元素加（支持广播与标量立即数，fp16/fp32） |
| | `0x41` | `ELEMENTWISE_SUB` | `VEC_Q` | `UB` 逐元素减（支持广播与标量立即数，fp16/fp32） |
| | `0x42` | `ELEMENTWISE_MUL` | `VEC_Q` | `UB` 逐元素乘（支持广播与标量立即数，fp16/fp32） |
| | `0x43` | `ELEMENTWISE_DIV` | `VEC_Q` | `UB` 逐元素除（复用 SFU `RCP`，支持广播与标量立即数，fp16/fp32） |
| | `0x44` | `RELU` | `VEC_Q` | `UB` 逐元素 ReLU：符号位清零，NaN 保持（fp16/fp32） |
| | `0x45` | `EXP` | `VEC_Q` | `UB` 逐元素指数 $e^x$，SFU 64 项 LUT（fp16/fp32） |
| | `0x46` | `RSQRT` | `VEC_Q` | `UB` 逐元素平方根倒数 $1/\sqrt{x}$，SFU 64 项 LUT + 1 次牛顿（fp16/fp32） |
| | `0x47` | `RCP` | `VEC_Q` | `UB` 逐元素倒数 $1/x$，SFU 64 项 LUT + 1 次牛顿（fp16/fp32） |
| | `0x48` | `REDUCE` | `VEC_Q` | `UB` 逐行归约：`MAX / SUM / SQUARE_SUM / ARGMAX` |
| | `0x49` | `CAST` | `VEC_Q` | `UB` 精度转换：`fp16 ↔ fp32` |

### 3.4 每条指令 32B 精确字节布局

每条指令前 8 字节固定为 `+0x00: uint32_t opcode`、`+0x04: uint32_t flags`，后 24 字节（`+0x08 .. +0x1F`）按指令定义如下：

| 指令 | `+0x08` (w2) | `+0x0C` (w3) | `+0x10` (w4) | `+0x14` (w5) | `+0x18` (w6) | `+0x1C` (w7) |
| --- | --- | --- | --- | --- | --- | --- |
| **`NOP / SYNC / HALT`** | `0` | `0` | `0` | `0` | `0` | `0` |
| **`SET_EVENT / WAIT_EVENT`** | `u32 engine` | `u32 eventId` | `0` | `0` | `0` | `0` |
| **`DMA_LOAD / DMA_STORE`** | `u32 localAddr` | `u32 ddrAddr` | `u32 rows` | `u32 rowBytes` | `u32 srcStride` | `u32 dstStride` |
| **`MTE_LOAD`** | `u32 dstAddr` | `u32 srcAddr` | `u32 rows` | `u32 cols` | `u32 srcStride` | `u32 reserved` (0) |
| **`FIXPIPE_STORE`** | `u32 dstAddr` | `u32 srcAddr` | `u32 biasAddr` | `u32 rows` | `u32 cols` | `u32 dstStride` |
| **`MATMUL`** | `u32 dstAddr` | `u32 lhsAddr` | `u32 rhsAddr` | `u32 M` | `u32 N` | `u32 K` |
| **`ELEMENTWISE_*`** | `u32 dstAddr` | `u32 lhsAddr` | `u32 rhsOrImm` | `u16 rows` (`+0x14`)<br>`u16 cols` (`+0x16`) | `u16 rhsBlk` (`+0x18`)<br>`u16 rhsStride` (`+0x1A`) | `u32 reserved` (0) |
| **`RELU / EXP / RSQRT / RCP`** | `u32 dstAddr` | `u32 srcAddr` | `u32 n` | `0` | `0` | `0` |
| **`REDUCE`** | `u32 dstAddr` | `u32 idxAddr` | `u32 srcAddr` | `u32 rows` | `u32 cols` | `u32 kind` |
| **`CAST`** | `u32 dstAddr` | `u32 srcAddr` | `u32 n` | `0` | `0` | `0` |

### 3.5 C++ 结构体布局参考（`eclipse_isa.h` 与 `eclipse_pkg.sv` 锁死）

```cpp
struct alignas(32) Instruction {
  uint32_t opcode; // +0x00
  uint32_t flags;  // +0x04
  union {
    struct { uint32_t w[6]; } raw;
    struct { uint32_t localAddr, ddrAddr, rows, rowBytes, srcStride, dstStride; } dma;
    struct { uint32_t dstAddr, srcAddr, rows, cols, srcStride, reserved; } mteLoad;
    struct { uint32_t dstAddr, srcAddr, biasAddr, rows, cols, dstStride; } fixpipe;
    struct { uint32_t dstAddr, lhsAddr, rhsAddr, M, N, K; } matmul;
    struct {
      uint32_t dstAddr, lhsAddr, rhsOrImm;
      uint16_t rows, cols, rhsBlk, rhsStride;
      uint32_t reserved;
    } ewise;
    struct { uint32_t dstAddr, srcAddr, n, rsvd0, rsvd1, rsvd2; } unary; // RELU / EXP / RSQRT / RCP / CAST
    struct { uint32_t dstAddr, idxAddr, srcAddr, rows, cols, kind; } reduce;
    struct { uint32_t engine, eventId, rsvd[4]; } event;
  };
};
static_assert(sizeof(Instruction) == 32, "Instruction packet must be 32 bytes");
```

---

## 4. `base[0..7]` 基址寄存器锁存规则

1. **只读模型**：芯片提供 8 个 32 位寄存器 `base[0..7]`。`base[0]` 硬连线恒为 `0`（写入忽略）；`base[1..7]` 由 Host 在启动执行前写入（例如 Decode 当前 `pos` 对应的 KV Cache 偏移、RoPE 行偏移），执行期间对 NPU 只读，无指令可修改。
2. **发射拍锁存**：`Sequencer` 在指令解码并发射入后端队列（`DMA_Q / MTE_Q`）的**同一拍**，按 `id = (flags >> 4) & 0x7` 读出 `base[id]`，计算 `eff_addr = raw_addr + base[id]`，把最终地址锁存进队列槽位；后端引擎不访问 `base[]`。
3. **作用字段与校验**：
   - `DMA_LOAD` / `DMA_STORE`：叠加到 `ddrAddr`（`w3`），要求无 32 位回绕、16B 对齐且落在合法 DDR 分区内。
   - `MTE_LOAD`：叠加到 `srcAddr`（`w3`, `UB`），要求不越出 `UB` 边界。
   - `FIXPIPE_STORE`：叠加到 `dstAddr`（`w2`, `UB`），要求不越出 `UB` 边界。
   - 其余指令：`BASE_REG_ID` 必须为 `0`。

---

## 5. `L0A / L0B / L0C` 16×16 分形寻址公式

令 $M_1 = \lceil M / 16 \rceil,\; K_1 = \lceil K / 16 \rceil,\; N_1 = \lceil N / 16 \rceil$，坐标拆分为块索引与块内偏移：
$m_1 = m \gg 4,\; m_0 = m \ \& \ 15$；$k_1 = k \gg 4,\; k_0 = k \ \& \ 15$；$n_1 = n \gg 4,\; n_0 = n \ \& \ 15$。

- **`L0A`（fp16，块内列连续，排布 `[M1, K1, K0=16, M0=16]`，每 16×16 块占 512B）**：
  $$\text{addr}_{L0A}(m, k) = \text{lhsAddr} + 2 \times \big(((m_1 \cdot K_1 + k_1) \cdot 16 + k_0) \cdot 16 + m_0\big)$$
  - Bank 映射：`bank = (addr >> 1) & 0xF`（`lhsAddr` 32B 对齐时恒等于 `m0`）。
  - `Cube` 每拍读一列 `A[16*m1 + (0..15), k]`，是连续 32B 横跨 Bank `0..15`，**0 冲突**。

- **`L0B`（fp16，块内行连续，排布 `[K1, N1, K0=16, N0=16]`，每 16×16 块占 512B）**：
  $$\text{addr}_{L0B}(k, n) = \text{rhsAddr} + 2 \times \big(((k_1 \cdot N_1 + n_1) \cdot 16 + k_0) \cdot 16 + n_0\big)$$
  - Bank 映射：`bank = (addr >> 1) & 0xF`（`rhsAddr` 32B 对齐时恒等于 `n0`）。
  - `Cube` 每拍读一行 `B[k, 16*n1 + (0..15)]`，是连续 32B 横跨 Bank `0..15`，**0 冲突**。

- **`L0C`（fp32，块内行连续，排布 `[M1, N1, M0=16, N0=16]`，每 16×16 块占 1024B）**：
  $$\text{addr}_{L0C}(m, n) = \text{dstAddr} + 4 \times \big(((m_1 \cdot N_1 + n_1) \cdot 16 + m_0) \cdot 16 + n_0\big)$$
  - Bank 映射：`bank = (addr >> 2) & 0xF`（`dstAddr` 64B 对齐时恒等于 `n0`）。
  - `Cube` 预加载/写回 `L0C` 以及 `Fixpipe` 读出 `L0C`，均按 `m0 = 0..15` 每拍访问连续 64B（16 个 fp32），横跨 Bank `0..15`，**16 拍/块、0 冲突**。

- **尾块补零、`MTE_LOAD` 转置与预排权重直载**：
  - `M / N / K` 不是 16 倍数时，`MTE_LOAD` 对分形块内越界位置自动写 `0`，保证 `Cube` 累加不受脏数据污染；`FIXPIPE_STORE` 写回 `UB` 时屏蔽 `m >= M` 或 `n >= N` 的越界元素。
  - **转置唯一归属 `MTE_LOAD`**：当 `MTE_TRANSPOSE_16X16 = 1` 时，源矩阵在 `UB` 中为行主序 `[rows, cols]`：
    - 目标为 `L0B`（如 `Q @ K^T` 中的 `K[N, K]`）：`rows = N, cols = K`，硬件读取 `UB[n, k]` 后按逻辑 `(k, n)` 写入 `L0B` 的 `((k1*N1+n1)*16+k0)*16+n0`；
    - 目标为 `L0A`（如 `A^T` 在 `UB` 存为 `[K, M]`）：`rows = K, cols = M`，硬件读取 `UB[k, m]` 后按逻辑 `(m, k)` 写入 `L0A` 的 `((m1*K1+k1)*16+k0)*16+m0`。
  - `DMA_LOAD` 直接写 `L0A / L0B` 时，要求 DDR 权重已离线按对应 16×16 分形格式排好，DMA 仅做纯字节搬运。

---

## 6. 各指令详细语义与约束

### 6.1 控制与同步（`NOP / SYNC / SET_EVENT / WAIT_EVENT / HALT`）
- `NOP`：无副作用，1 拍丢弃。
- `SYNC`：前端暂停发射，等待 `DMA_Q / MTE_Q / CUBE_Q / VEC_Q` 全部为空、所有引擎空闲且全部在飞 DDR 写返回后继续。
- `SET_EVENT(engine, eventId)`：作为尾标记进入 `engine` 对应队列；当该队列内所有先序指令均执行完成（写数据对目标存储可见）后，置 `e[eventId] = 1`。若此时 `e[eventId]` 已为 `1`（重复置位未消费），模拟器与 RTL 触发断言错误。
- `WAIT_EVENT(engine, eventId)`：进入 `engine` 对应队列；到达队头时阻塞该队列直至 `e[eventId] == 1`，随后原子清 `e[eventId] = 0` 并放行后续指令，不阻塞其他引擎队列。
- `HALT`：停止继续取指，等待所有队列及在飞 DDR 写回清空后置位完成状态停机（与 Host 配置的 `cmd_count` 任一先到即停机）。

### 6.2 `DMA_LOAD / DMA_STORE`
- 纯按字节 2D 搬运：共 `rows` 行，每行 `rowBytes` 字节，源行距 `srcStride` 字节、目标行距 `dstStride` 字节。
  - `DMA_LOAD`：`local[r * dstStride + b] = ddr[eff_ddrAddr + r * srcStride + b]`（`localAddr` 可在 `UB / L0A / L0B`）。
  - `DMA_STORE`：`ddr[eff_ddrAddr + r * dstStride + b] = local[r * srcStride + b]`（`localAddr` 仅限 `UB`）。
- 彻底移除旧 `cols` 与 `ARGMAX` 的 `cols=2*count` 绕路（搬运 `u32` 索引直接写 `rowBytes = 4`）。
- 要求 `localAddr`、`eff_ddrAddr` 均为 16B 对齐；行宽不足 16B 或非 16B 倍数按向上取整 16B 突发计费。

### 6.3 `MTE_LOAD`
- 从 `UB`（起始地址 `eff_srcAddr = srcAddr + base[baseRegId]`，行距 `srcStride` 字节，`0` 表示 `cols * elemBytes`）读取行主序 `[rows, cols]` 矩阵，重排为 16×16 分形写入 `dstAddr`（`L0A` 或 `L0B`）。
- `SRC_DTYPE` 当前仅支持 `FP16`（`0`）；若 `MTE_TRANSPOSE_16X16 = 1`，同步完成行列转置，写入目标逻辑尺寸变为 `[cols, rows]`。

### 6.4 `FIXPIPE_STORE`
- 从 `L0C`（`srcAddr`，fp32 分形 `[rows, cols]`）读取结果，按顺序执行：
  1. 若 `FIXPIPE_BIAS_EN = 1`：读取 `UB[biasAddr]` 中的 `[1, cols]` 向量，数据类型由 `FIXPIPE_BIAS_FP32` 独立指定（`0 = fp16` 先无损转 fp32，`1 = fp32` 直接读，这样 `dstDtype=fp32` 也能直接融合 Qwen 的 fp16 bias），逐列加到当前 fp32 值上；
  2. 若 `FIXPIPE_RELU_EN = 1`：在 fp32 下执行 `max(val, +0.0)`（负数置 `+0.0`，NaN 保持）；
  3. 按 `DST_DTYPE` 写出到 `UB[eff_dstAddr]`（`dstStride == 0` 表示 packed）：`FP16` 做 IEEE 754 RNE 舍入写 2B，`FP32` 原样写 4B；越出 `[rows, cols]` 的尾块不写入 `UB`。

### 6.5 `MATMUL`
- 计算 `L0C[dstAddr] = L0A[lhsAddr] × L0B[rhsAddr]`，逻辑尺寸 `A[M, K]`、`B[K, N]`、`C[M, N]`（`L0A / L0B` 必须已为标准 16×16 分形布局）。
- 仅支持 `SRC_DTYPE = FP16`（`0`）；结果在 `L0C` 内为 `fp32` 分形。
- `MM_ACCUMULATE = 0`：覆盖写入 `L0C`；`MM_ACCUMULATE = 1`：对每个 16×16 输出子块先预加载旧 `L0C`（fp32），再按 `k = 0..K-1` 顺序做 `fp16 × fp16 + fp32`（RNE）累加并写回 `L0C`，跨 K 块零 fp16 舍入误差。
- 约束：`ceil(M/16)*16 * ceil(K/16)*16 * 2 <= 64KB`、`ceil(K/16)*16 * ceil(N/16)*16 * 2 <= 64KB`、`ceil(M/16)*16 * ceil(N/16)*16 * 4 <= 64KB`（且各不越界）。

### 6.6 `ELEMENTWISE_ADD / SUB / MUL / DIV`
- `dst / lhs / rhs` 均位于 `UB` 且行连续，输出形状 `[rows, cols]`（`rows, cols <= 65535`；超大 1D 向量如整行 vocab 不直接做带广播的 EWISE，无广播时可拆 2D 或分块，vocab 归约走 `REDUCE` 的 32 位 `cols`），支持 `SRC_DTYPE = FP16` 或 `FP32`（输入输出同类型，内部统一 fp32 计算，输出 `FP16` 时 RNE 舍入）。
- **张量模式（`EWISE_IMM_EN = 0`）**：`w4` 为 `rhsAddr`（`UB`）。第 `(r, c)` 个输出元素取 `rhs[r * rhsStride + (c % rhsBlk)]`，要求 `rhsBlk > 0` 且整除 `cols`；`rhsStride = 0` 为行广播，`rhsBlk = 1, rhsStride = 1` 为列广播，`rhsBlk = 32, rhsStride = 32` 覆盖 RoPE 块重复。
- **立即数模式（`EWISE_IMM_EN = 1`）**：`w4` 为 IEEE 754 fp32 标量位模式，直接广播到所有输出元素（`rhsBlk / rhsStride` 置 `0`），省掉小常量 DMA。
- **原地与重叠规则**：`dst == lhs` 完全重合允许（部分重叠禁止）；`dst == rhs` 仅在非广播（`rhsBlk == cols && rhsStride == cols`）且完全重合时允许，广播模式禁止 `dst` 与 `rhs` 任何重叠（`EWISE_IMM_EN = 1` 时仅受 `dst / lhs` 规则约束）。`cmodel_exec` 与 `hazard_check.py` 按此统一校验。
- `ELEMENTWISE_DIV` 硬件复用 SFU `RCP` 再乘 `lhs`（精度合同见 `docs/spec/accuracy.md`）。

### 6.7 `RELU / EXP / RSQRT / RCP`
- 4 条独立一元指令共用相同布局，对 `UB[srcAddr]` 起的连续 `n` 个元素执行运算写入 `UB[dstAddr]`，支持 `SRC_DTYPE = FP16` 或 `FP32`（同类型进出），支持原位（`dstAddr == srcAddr`）：
  - `RELU`：符号位清零（负数置 `+0.0`），NaN 保持；
  - `EXP`：$e^x$，SFU 64 项 ROM 分段线性 LUT；
  - `RSQRT`：$1/\sqrt{x}$，SFU 64 项 ROM 分段线性 LUT + 1 次牛顿迭代；
  - `RCP`：$1/x$，SFU 64 项 ROM 分段线性 LUT + 1 次牛顿迭代。
- 不再提供硬件 `SILU`；`SILU(x) = x / (1 + exp(-x))` 由编译器用 `ELEMENTWISE_MUL(imm=-1.0)` + `EXP` + `ELEMENTWISE_ADD(imm=1.0)` + `ELEMENTWISE_DIV`（或 `RCP` + `MUL`）在 `UB` 内拼接。

### 6.8 `REDUCE`
- 对 `UB[srcAddr]` 的 `[rows, cols]`（packed，支持 `rows, cols` 达 32 位，覆盖 `vocab = 151936`）逐行归约，输出值 `[rows, 1]` 写入 `UB[dstAddr]`；`ARGMAX` 额外写 `[rows, 1]` 的 `u32` 局部行内索引（0 起）到 `UB[idxAddr]`（其他 `kind` 时 `idxAddr` 必须为 `0`）。
- 支持 `SRC_DTYPE` 为 `FP16` 或 `FP32`，`DST_DTYPE` 为 `FP16` 或 `FP32`（指令内一律 fp32 累加/比较，写回按 `DST_DTYPE` 决定是否做 RNE 舍入）。
- 语义：NaN 视为最大且获胜、`+0.0 > -0.0`、并列最值取最小索引、溢出按 IEEE 产生 `inf` 不饱和。

### 6.9 `CAST`
- 对 `UB[srcAddr]` 起的连续 `n` 个元素做精度转换写入 `UB[dstAddr]`：
  - `SRC_DTYPE = FP16, DST_DTYPE = FP32`：精确无损拓宽；
  - `SRC_DTYPE = FP32, DST_DTYPE = FP16`：IEEE 754 RNE 舍入（溢出产生 `inf`）。
- 禁止 `dst` 与 `src` 部分重叠（不同位宽原地写会破坏未读数据）。

---

## 7. `.easm` v0.3 文本语法与示例

- 每行一条指令，空白行及 `#` / `//` 开头为注释；**彻底取消 `desc=0x...`**。
- 采用 `OPCODE key=value ...` 形式；缺省值可省略：
  - `dtype` 默认 `fp16`（可选 `fp16 / fp32`）；`REDUCE` 省略 `dstDtype` 时默认等于 `dtype`；
  - `base` 默认 `0`；`trans`、`acc`、`bias`、`relu`、`idx` 默认 `0`（`bias` 非 `0` 时置 `FIXPIPE_BIAS_EN = 1`，`biasDtype` 默认 `fp16`）；
  - `imm=` 出现时自动置 `EWISE_IMM_EN = 1`，支持十进制浮点（如 `imm=-1.0`）或 fp32 十六进制位模式（如 `imm=0xbf800000`）。

| 指令 | `.easm` 语法 |
| --- | --- |
| `NOP / SYNC / HALT` | `NOP` / `SYNC` / `HALT` |
| `SET_EVENT / WAIT_EVENT` | `SET_EVENT engine=DMA\|MTE\|CUBE\|VEC event=0..7`（`WAIT_EVENT` 同） |
| `DMA_LOAD / DMA_STORE` | `DMA_LOAD local=0x... ddr=0x... rows=R rowBytes=B srcStride=S dstStride=D [base=0..7] [dtype=fp16\|fp32]` |
| `MTE_LOAD` | `MTE_LOAD dst=0x... src=0x... rows=R cols=C srcStride=S [trans=0\|1] [base=0..7] [dtype=fp16]` |
| `FIXPIPE_STORE` | `FIXPIPE_STORE dst=0x... src=0x... rows=M cols=N dstStride=S dstDtype=fp16\|fp32 [bias=0x...] [biasDtype=fp16\|fp32] [relu=0\|1] [base=0..7]` |
| `MATMUL` | `MATMUL dst=0x... lhs=0x... rhs=0x... M=M N=N K=K acc=0\|1 [dtype=fp16]` |
| `ELEMENTWISE_*` | `ELEMENTWISE_ADD dst=0x... lhs=0x... rhs=0x... rows=R cols=C blk=B stride=S [dtype=fp16\|fp32]`<br>或立即数：`ELEMENTWISE_MUL dst=0x... lhs=0x... imm=-1.0 rows=R cols=C [dtype=fp16\|fp32]` |
| `RELU / EXP / RSQRT / RCP` | `EXP dst=0x... src=0x... n=N [dtype=fp16\|fp32]`（`RELU / RSQRT / RCP` 同） |
| `REDUCE` | `REDUCE dst=0x... idx=0x... src=0x... rows=R cols=C kind=MAX\|SUM\|SQUARE_SUM\|ARGMAX [dtype=fp16\|fp32] [dstDtype=fp16\|fp32]` |
| `CAST` | `CAST dst=0x... src=0x... n=N srcDtype=fp16\|fp32 dstDtype=fp16\|fp32` |

### 示例 1：双缓冲/事件同步 Matmul（`UB → MTE → L0A/L0B → Cube → L0C → Fixpipe → UB`）

```text
DMA_LOAD      local=0x10000000 ddr=0x80000000 rows=128 rowBytes=32  srcStride=64  dstStride=32  base=1
DMA_LOAD      local=0x10001000 ddr=0x80004000 rows=16  rowBytes=256 srcStride=256 dstStride=256
SET_EVENT     engine=DMA event=0

WAIT_EVENT    engine=MTE event=0
MTE_LOAD      dst=0x10080000 src=0x10000000 rows=128 cols=16  srcStride=32
MTE_LOAD      dst=0x10090000 src=0x10001000 rows=16  cols=128 srcStride=256
SET_EVENT     engine=MTE event=1

WAIT_EVENT    engine=CUBE event=1
MATMUL        dst=0x100A0000 lhs=0x10080000 rhs=0x10090000 M=128 N=128 K=16 acc=0
SET_EVENT     engine=CUBE event=2

WAIT_EVENT    engine=MTE event=2
FIXPIPE_STORE dst=0x10010000 src=0x100A0000 rows=128 cols=128 dstStride=256 dstDtype=fp16
SET_EVENT     engine=MTE event=3

WAIT_EVENT    engine=DMA event=3
DMA_STORE     local=0x10010000 ddr=0x80010000 rows=128 rowBytes=256 srcStride=256 dstStride=256
SYNC
HALT
```

### 示例 2：编译器在 UB 内拼接 `SILU(x) = x / (1 + exp(-x))`（含 `CAST` 与 `imm=`）

```text
# 分块 tile [16, 1024] (n=16384)：x_fp16 占 32KB (0x10000000..0x10008000)，
# x_fp32 占 64KB (0x10010000..0x10020000)，tmp_fp32 占 64KB (0x10020000..0x10030000)
CAST            dst=0x10010000 src=0x10000000 n=16384 srcDtype=fp16 dstDtype=fp32
ELEMENTWISE_MUL dst=0x10020000 lhs=0x10010000 imm=-1.0 rows=16 cols=1024 dtype=fp32
EXP             dst=0x10020000 src=0x10020000 n=16384 dtype=fp32
ELEMENTWISE_ADD dst=0x10020000 lhs=0x10020000 imm=1.0  rows=16 cols=1024 dtype=fp32
ELEMENTWISE_DIV dst=0x10020000 lhs=0x10010000 rhs=0x10020000 rows=16 cols=1024 blk=1024 stride=1024 dtype=fp32
CAST            dst=0x10000000 src=0x10020000 n=16384 srcDtype=fp32 dstDtype=fp16
SYNC
HALT
```

---

## 8. 时序与性能模型

v0.3 彻底废弃 v0.2 串行周期公式，模拟器采用事件驱动架构时序模型（含 32B 取指、4 队列并发、`UB` 32-bank 3 端口仲裁、DDR 延迟/在飞/突发计费、`Cube` 16×16 子块排空、10 项 `perf_*` 计数器，并提供 `--no-overlap` 开关作串行对照），详细参数与硬件流水级数见 `docs/spec/hardware.md`。
