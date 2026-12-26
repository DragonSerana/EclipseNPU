# Qwen2.5-0.5B 算子审计（H3.1）

> 依据：docs/plans/h3-plan.md + docs/plans/roadmap.md 的 H3 段。
> 目的：把"Qwen2.5-0.5B 需要哪些算子"回答成"每个算子映射到哪个 ISA op、缺口是什么、怎么决策"，据此冻结 ISA v0.2。
> 范围：prefill（seq=128）为主，decode（seq=1）在每节末尾单独标注对 ISA 的影响。

## 0. 模型配置

| 项 | 值 | 备注 |
| --- | --- | --- |
| hidden_size H | 896 | |
| num_hidden_layers L | 24 | |
| num_attention_heads | 14 | |
| num_key_value_heads | 2 | GQA，比值 7 |
| head_dim d | 64 | 14×64=896（Q），2×64=128（K/V） |
| intermediate_size I | 4864 | SwiGLU |
| vocab_size V | 151936 | |
| rms_norm_eps | 1e-6 | |
| rope_theta | 1e6 | |
| tie_word_embeddings | **true（已核实）** | `model.safetensors` 无 `lm_head.weight`，复用 `model.embed_tokens.weight` |
| QKV bias | **有（已核实）** | 每层 `q_proj.bias [896]`、`k_proj.bias [128]`、`v_proj.bias [128]`；`o_proj` / MLP 无 bias |
| torch_dtype | **bfloat16（已核实）** | 共 290 个 tensor（2 全局 + 24×12），转换时先升 fp32 再一次性舍入到 fp16 |

### 权重体积（fp16，2B/元素）

| 矩阵 | 形状 | 字节 | 说明 |
| --- | --- | --- | --- |
| W_embed | [151936, 896] | ~260MB | 若未 tie，占独立 260MB |
| W_qkv | [896, 1152] | ~1.97MB | Q=896 + K=128 + V=128 |
| W_gate | [896, 4864] | ~8.31MB | |
| W_up   | [896, 4864] | ~8.31MB | |
| W_down | [4864, 896] | ~8.31MB | |
| W_lm   | [896, 151936] | ~260MB | 若 tie 则复用 W_embed |

- 每层 MLP ≈ 8.31×3 = 24.9MB；×24 层 ≈ 598MB。
- 每层 QKV ≈ 1.97MB；×24 ≈ 47MB。
- 若 untie：lm_head+embed ≈ 520MB。
- **总权重 ≈ 1.14GB（fp16）** → DDR 必须扩到 2GB（v0.1 是 1GB，`DDR_SIZE=0x40000000`；v0.2 已改为 `0x80000000`）。这点与已冻结的 v0.2 规划一致。

## 1. 逐算子 ISA 分解（prefill seq=128）

下面每个算子都标：**算子 → 需要的 ISA op → 缺口 → 决策**。

### 1.1 嵌入层（embedding，token → hidden）

- 输入 token_ids[seq]，输出 hidden[seq, 896]。
- 每个 token 取 W_embed 的一行（896×2=1792B，行与行之间在内存里连续，pitch=1792）。
- **ISA op**：对每个 unique token 一次 `DMA_LOAD`，`rows=1, cols=896, srcStride=1792`。
- **地址**：token id 属于 per-input 信息，编译期已知 → 直接烘焙进 descriptor。
- **缺口**：无新 op（v0.1 的 DMA_LOAD 够用）。
- **决策**：**GATHER 推到 v0.3**，先用逐行 DMA_LOAD。cycle 数据见 §3.1。

### 1.2 QKV 投影

- 输入 hidden[seq, 896]，输出 q/k/v 拼接 [seq, 1152]。
- `[seq, 896] @ [896, 1152]`，M=seq，N=1152，K=896。W_qkv ≈ 1.97MB，**超过 512KB SRAM**。
- **ISA op**：MATMUL，需 N 分块。lhs [seq, 896] 跨 N-tile 驻留（只 load 一次）。
- **缺口**：编译器从"只切 K"升级到"M/N/K 三维都能切"（这是 H3 编译器最大的活）。
- **决策**：N_tile=64 → dst tile `128×64×2=16KB`，lhs `128×896×2=229KB`，rhs tile `896×64×2=114KB`，共 359KB < 512KB。
- 分块后每层需要 N 切 1152/64=18 块。

### 1.3 RoPE

- 作用在 Q[seq, 14, 64] 和 K[seq, 2, 64] 的最后一维 64。
- cos/sin 表宿主预计算放 DDR（shape [seq, 32]，因为是 d/2=32 对频率，广播到所有 head）。
- rotate_half：`out[..d/2] = x1*cos − x2*sin`，`out[..d/2:] = x1*sin + x2*cos`。
- **ISA op**：4× EWISE_MUL + 2× EWISE_SUB/ADD + 广播 cos/sin（[seq,32] 广播到 [seq, head, 64]）。
- **缺口**：v0.1 只有 ELEMENTWISE_ADD；需要 **EWISE_MUL**、**EWISE_SUB**、**EWISE 的 broadcast 说明**。
- **决策**：**不需要 GATHER**。x1/x2 是连续 dim 轴的前后半段，属于连续内存块，直接做元素级乘加即可。GATHER 推 v0.3。
- 每 token 的 cos/sin 地址也是 per-input 烘焙（位置 → 频率表的偏移）。

### 1.4 Attention

- Q[seq, 14, 64]，K[seq, 2, 64]，V[seq, 2, 64]；GQA 比值 7（query head h 用 kv head h//7）。
- **scores**：对每个 q-head，`Q[seq,64] × K^T[64,seq] → [seq, seq]`。需要 K^T（转置 layout）。
- **scale** = 1/√64 = 0.125，在 fp16 里**精确**（2 的幂），直接折叠进 Q 权重。
- **softmax**（两遍，scores 128×128×2=32KB 整个放得进 SRAM，不需要 flash 分块）：
  1. 按行 max → 广播减；
  2. EXP → 按行 sum → 倒数 → 广播乘。
- **PV**：`[seq, seq] @ V[seq, 64] → [seq, 64]`。
- **ISA op**：MATMUL、EWISE_MUL（scale）、**REDUCE（按行 max / 按行 sum）**、EWISE 广播减/乘、**ACT{EXP}**、**EWISE_DIV**、MATMUL（PV）。
- **缺口**：REDUCE{kind=MAX/SUM}（沿最后一维归约、输出 [rows,1]，无 axis 字段）、ACT{EXP}、EWISE_DIV、EWISE broadcast、MATMUL 的 transpose layout（K^T）。
- **决策**：**"EclipseAttention"降级成一组组合 pattern**（QK^T → rowwise max → 广播减 → EXP → rowwise sum → 广播除 → PV），不引入独立 attention 指令。KV cache 用静态地址 DMA（decode 时每步追加）。

### 1.5 RMSNorm（pre/post）

- 输入 x[seq, 896]，按最后一维归一化。
- 公式：`x / sqrt(mean(x²)+eps) * gamma`。
- **ISA op**：
  - mean(x²)：REDUCE{kind=SQUARE_SUM}（平方折进归约的输入端，不单独发一条 EWISE_MUL(x,x)——x[128,896] 已占 224KB，再来一块 x² 就顶到 512KB 上限）；
  - /896、+eps、sqrt、倒数：ACT{RSQRT}（1/896 走标量广播的 EWISE_MUL）；
  - x × (1/√(mean+eps)) × gamma：EWISE_MUL + 广播（gamma[896]）。
- **缺口**：REDUCE{SQUARE_SUM}、ACT{RSQRT}、EWISE broadcast。
- **决策**：ACT 加 RSQRT kind；REDUCE 加 SQUARE_SUM kind（省一个 224KB 的 SRAM 缓冲）。

### 1.6 SwiGLU（MLP）

- gate = `x @ W_gate[896,4864]`；up = `x @ W_up[896,4864]`；silu(gate)×up → [seq,4864]；down = `[seq,4864] @ W_down[4864,896]`。
- **ISA op**：
  - gate/up 两个 MATMUL，K=896，N=4864（N 分块）；
  - silu：ACT{SILU}（`x·σ(x)`，一条指令）；
  - ×：EWISE_MUL；
  - down：MATMUL，**K=4864 > 1024 上限，必须 K 分块**，且 N=896。
- **缺口**：ACT{SILU}、EWISE_MUL。
- **决策**：silu 拆成 5 条指令 vs ACT{SILU} 一条 → 选后者。

### 1.7 down_proj（K=4864 的量"第一次真正出现"）

- `[seq, 4864] @ [4864, 896]`，M=seq，N=896，K=4864。
- **关键：K=4864 必须切成 ≤1024 的块**，且 K+N 两维都要切（见 §4.2 SRAM 预算推演）。
- 跨块 fp16 累加**精度问题第一次真的出现** → 驱动 fp32 ACC + MOVER 的取舍（§3.2 实验）。
- **决策**：若 K 分块精度实验过大，则把 fp32 ACC + MOVER **推到 v0.3**（计划 §3 第 2 条）；否则 v0.2 就上。

### 1.8 lm_head

- 输入 hidden[seq, 896]，输出 logits[seq, 151936]。
- `[seq, 896] @ [896, 151936]`，N=151936 巨大，必须 N 分块。
- 推理只需 **argmax per row**，不需要完整 softmax。
- **ISA op**：MATMUL（N 分块）+ REDUCE{ARGMAX}。
- **缺口**：REDUCE_ARGMAX 的设计（索引类型、tie/NaN 语义、分块怎么合并）。
- **决策（已确认）**：**走"全 logits 落 DDR 再逐行整块 REDUCE"**，不做流式合并——实测只差 0.44%（账见 h3-plan §3 第 4 条），而流式合并要给描述符加 `accumulate` + `indexBase`。索引必须 u32（vocab 151936 > 65535，也 > fp16 能精确表示的 2048）。编码见 docs/spec/isa.md §7。

## 2. decode（seq=1）对 ISA 的额外影响

- 主要算子变成 M=1 的 **GEMV**：16×16 阵列会浪费 15/16 的 lane。
- 计划 §5 已记：这是 H3.5 开工时要再决定的事（cycle 模型改成 ceil(M/16)×ceil(N/16)，还是先只写文档）。
- decode 不新增 op 需求；唯一的 run-time 差异是 **KV cache 按步追加**（静态地址 DMA，每步烘焙新位置）。

## 3. 实验记录

### 3.1 GATHER vs 逐行 DMA（cycle 对比，用现有模型算，未写代码）

逐行 DMA（嵌入层，128 个 token，每行 1792B，16 对齐）：

- 每行：`rowBytes=1792`，`bursts = 1792/16 = 112`；
- `cycles = ceil(112×16 / 32) + 16 = ceil(1792/32) + 16 = 56 + 16 = 72`/行；
- 128 行 ≈ `128 × 72 = 9216` cycle。

若用**元素级 GATHER**（128 元素/cycle 的 SIMD 读 + 搬运）：每行 896 元素 ≈ 7 cycle，128 行 ≈ 896 cycle，且若 token 地址连续可一次读多个。

**结论**：逐行 DMA 92xx cycle 在整个 prefill（~万级）里占比小，且**嵌入行本身是连续内存**，GATHER 的"随机读"优势用不上。**GATHER 推到 v0.3**。唯一需要 GATHER 的场景是**非连续元素访问**，但 RoPE/attention 通过连续布局 + 广播都避开了（§1.3）。

### 3.2 down_proj K 分块精度（fp16 跨块累加）——已跑，PASS

- 目标：`[128, 4864] @ [4864, 896]`，K-tile=1024 分 5 块（4×1024 + 1×768），块间 fp16 累加（ISA v0.1 的 `accumulate=1` 语义，读回的 dst 是 fp16）。
- 判据与 tools/verify.py 一致：cos ≥ 0.999 且 `err = max|C−G| / max|G|` < 1e-2。
- 数据（seed=0，torch fp32 参考）：

  | 方案 | cos | err | |
  | --- | --- | --- | --- |
  | 单块 fp16（v0.1 baseline，K≤1024） | 0.999995 | 3.8e-4 | 基线 |
  | **跨块 fp16 累加（K=4864, 5 块）** | **0.999995** | **6.9e-4** | **PASS** |
  | fp32 跨块累加 | 1.000000 | 2.8e-7 | 精确但非必需 |

- **决策（已确认）**：跨块 fp16 累加 err=6.9e-4，远低于 1e-2，只比单块基线退化约 1.8×。按计划 §3 第 2 条**"过了就把 fp32 ACC + MOVER 延到 v0.3"**——实验 PASS → **fp32 ACC + MOVER 推到 v0.3，v0.2 不上**。这缩小了 v0.2 改动面。
- **注意**：K=4864 分 5 块含 1 块 768 余数，当前 `MatmulLowering` 要求 `K % tileK == 0` 否则 `llvm_unreachable`，所以编译器升级必须处理余数块（§3.4 三维 tiling 的附属项）。

## 4. ISA v0.2 变更建议（每条标注由哪个算子驱动）

| # | 变更 | 驱动算子 | 类型 |
| --- | --- | --- | --- |
| 1 | ELEMENTWISE_SUB / MUL / DIV | SwiGLU、RoPE、RMSNorm、softmax | 新 op |
| 2 | REDUCE{kind} | softmax、RMSNorm、lm_head | 新 op（已决策，§4.4） |
| 3 | ACT kind 扩宽为 {RELU, EXP, RSQRT, SILU} | softmax、RMSNorm、SwiGLU | 合同修订（已决策，§4.1） |
| 4 | EWISE broadcast 说明 | RoPE、RMSNorm、softmax | 合同修订 |
| 5 | REDUCE 的归约方向与语义合同（无 axis 字段、tie/NaN、固定树 + fp32 累加） | softmax、RMSNorm、lm_head | 合同修订（已决策，§4.4） |
| 6 | MATMUL 加 transA/transB | attention（K^T，KV cache） | 合同修订（已决策，§4.3） |
| 7 | DDR 扩 2GB | 总权重 1.14GB | 一条宏 |
| 8 | DMA_LOAD_ASYNC + WAIT tag | 双缓冲掩盖搬运 | **仅冻结编码**，不写编译器支持 |

### 4.1 UNARY vs 扩展 ACT —— **已决策：扩 ACT 的 kind 枚举**

- 方案对比：计划 §1 原本写"新增 UNARY op{EXP, RSQRT, RECIP, SILU}"。但 ACT 与它指令形状完全相同（`dst, src, n, kind`），另起 UNARY opcode 会造成功能重叠的冗余 opcode。
- **确认决策**：把 ACT 的 kind 枚举**扩为 `{RELU, EXP, RSQRT, SILU}`**，**不新增 UNARY opcode**。倒数不单独设 kind——四则里的 `ELEMENTWISE_DIV` 已覆盖"除以分母"，softmax 直接用 DIV。
- 语义说明：RELU/SILU 是**激活函数**，EXP/RSQRT 是**元素级特殊函数**（softmax/RMSNorm 的归一化数学）——两者按指令形状看都属"元素级 unary/特殊函数"，共用一条指令、按 kind 区分，与业内 SFU（Special Function Unit，一条 SFU 算 exp/rsqrt 等）一致。文档里保留 ACT 名但注明"kind = 元素级 unary 函数（激活+特殊函数）"。
- 影响：v0.2 实际新 op 是 **ELEMENTWISE_SUB/MUL/DIV + REDUCE**。

### 4.2 down_proj 的 SRAM 预算（修正计划的一个假设）

计划写"K-tile=1024 分 5 块"。但若**只切 K 不切 N**：

- dst `[128,896]×2 = 229KB`（跨 K 累加驻留）；
- 单块 lhs `[128,1024]×2 = 256KB`；
- 单块 rhs `[1024,896]×2 = 1.75MB` → **远超 512KB**。

所以 down_proj **必须 K+N 两维都切**：N_tile=64 时

- dst `128×64×2 = 16KB`；
- lhs `128×1024×2 = 256KB`（跨 N-tile 驻留，只 load 一次）；
- rhs `1024×64×2 = 128KB`；
- 共 `400KB < 512KB`。

**结论**：M/N/K 三维 tiling 是必要项，不是可选优化。

**补一半账（R2 回填，2026-10）**：上面只算了**容量**。R2 用 RTL 把**端口 + 布局**那一半也算出来了（旧 R2 笔记在 Git 历史可查，结论已并入 `docs/spec/hardware.md` §2）：

- **lhs 的 256KB 是跨步访问的**：阵列每个 k 步要读它的 16 行（`lhs[0..15][k]`），地址相差 K。而 **K=1024 是 2 的幂、bank 数 32 也是 2 的幂 → `1024 % 32 = 0`** → **这 16 个读全落同一个 bank，16 路冲突**（R2 用玩具尺寸实测：行距 128 时 16 拍；改成 129 后 1 拍）。
- **lhs 和 rhs 不能共用同一个 bank 空间**：一个是跨步访问、一个是连续访问，撞在一起每个 bank 拿 2 个（R2 实测卡在 2 拍，padding 和 XOR 都治不了）。
- **所以"一块 512KB 装 dst+lhs+rhs"在容量上成立、在端口上不成立。** 结论的形状是**分开 operand buffer**（即 `docs/spec/hardware.md` 里的 `L0A / L0B / L0C`），`N_tile` 的选取依据从"容量够不够"改成"**容量 + 端口预算**"。
- 好消息：DMA 侧不是瓶颈。复用倍数 8 → DMA 平均只要 **4 个数/拍**，上限 `DMA_BYTES_PER_CYCLE=32B` = 16 个数/拍，**4 倍余量**。真正要花钱的是 SRAM 读端口。


### 4.3 MATMUL transpose layout（K^T）—— **已决策：MATMUL 加 transA/transB 标志**

- attention 需要 `Q @ K^T`。v0.1 只有 MK×KN。
- 方案对比：(a) MATMUL 加 transpose 标志；(b) 编译器在 DMA_LOAD 时把 K 转置读入 SRAM、复用现 MATMUL。
- **(b) 不可行**：v0.1 的 DMA 语义是 `元素(i,j) = base + i*srcStride + j*dtype_size`，即**拷 rows 行、每行 cols 个连续元素**——只能连续读，`cols` 是连续、`srcStride` 只跨行，**读不出列**。DMA_LOAD/STORE 无法转置。
- **确认决策**：走 **(a)**，在 `MatmulParam` descriptor 加 `transA`/`transB` 标志位（Q@K^T 用 `transB=1`），**不新增 opcode**；cycle 不变（M/N/K 与 MAC 数一致）。这与业内标准一致（cuBLAS/CUTLASS 的 transA/transB、oneDNN、TPU MXU 的 `A@B^T`；transformer 主力配置就是 NT：A 正常、B 转置，因权重常按 `[out,in]` 存）。
- 落地：cmodel / verifier / MatmulLowering 处理 `transB`。

### 4.4 REDUCE 的编码 —— **已决策：无 axis 字段，ARGMAX 双输出**

- **归约方向不需要 axis 字段**：硬件只看"一块 packed SRAM + 每行多少元素"，`cols` 就是轴——沿最后一维归约、输出 `[rows,1]`；整块归约写 `rows=1`（SRAM 里操作数必须 packed，`[1, rows*cols]` 是合法视图）。对四家 ISA 的核对一致：PTX `redux.sync`、RVV `vredsum`、SVE `FADDV`、昇腾 `WholeReduceSum` 的描述符里**都没有 axis 字段**——axis 是张量层的概念，ISA 层靠元素排布隐含表达。dialect 也不留这个属性（只能取一个值的属性就是冗余），"不支持 dim 0"的检查放在 linalg.reduce → eclipse.reduce 的 conversion 里报。
- **kind 收敛为 `{MAX, SUM, SQUARE_SUM, ARGMAX}`**，逐个有驱动算子（§1.4/§1.5/§1.8）；MIN、MEAN 不加（mean = SUM + 标量广播乘）。
- **ARGMAX 必须双输出**（值 + 索引）：值用于跨块比较，索引是最终产物。**索引必须 u32**——vocab 151936 超过 fp16 能精确表示的整数上限 2048，也超过 uint16 的 65535（昇腾的 fp16 索引就卡在 65535）。这是 ISA 里第一个非 fp16 数据，IR 层怎么表达留到实现时定。
- **数值合同**：行内固定二叉归约 + **指令内 fp32 累加器**（≠ v0.3 的 fp32 ACC 区——后者是跨指令、放在内存里的累加区）。实测 896 元素：顺序 fp16 rel err **1.9e-2**（已爆 1e-2 容差）、二叉 fp16 1.1e-3、二叉 fp32 1.1e-7。tie 取第一个；NaN 视为最大（argmax 返回第一个 NaN 的索引）；溢出走 IEEE inf，不学昇腾的饱和钳位。
- **列规约（沿 major 维）不设独立模式**（无驱动算子），两条绕法与周期账见 §5 与 docs/spec/isa.md 文末。
- 语义与周期模型：docs/spec/isa.md §7；数值合同：docs/spec/accuracy.md。

## 5. 已知限制 / 待核实

- **tie_word_embeddings**：**已核实为 `true`**（本地下载的 `Qwen/Qwen2.5-0.5B` `config.json` 与 `model.safetensors` 均确认无 `lm_head.weight`）。`lm_head` 复用 `model.embed_tokens.weight`，`weights.bin` 实测 **942.66 MiB**（fp16，4KB 对齐，无 `Wqs/Wks`）。
- **QKV bias**：**已核实存在**（`q_proj.bias [896]`、`k_proj.bias [128]`、`v_proj.bias [128]`）。`layer_attn_*.mlir` 已补上三处 bias 加法，并去掉 `Wqs/Wks` 改用 `Q1/Q2` 拆两半法（`memref.subview` → strided DMA）。
- **真实权重巨激活实测（2026-12）**：用 `tools/qwen_layer_parity.py` 扫描全部 24 层发现，第 3–21 层存在 `max|x| ≈ 1725` 的巨激活；激活本身未超 fp16（65504），但 **RMSNorm 的中间量 `sumsq = Σ x² ≈ 3.06e6` 直接溢出 fp16 → `inf`**，导致 `rsqrt(inf) = 0`。阶段 1 临时在 `layer_attn_*.mlir` 与 `layer_mlp.mlir` 中给 RMSNorm 加 `xs = X * (1/16)`（`c_eps_s = 896*eps/256`，`gamma_s` 不变）兜住溢出；实测 Layer 12 decode 从 `cos=0.974 / err=2.26e-1` 恢复到 **`cos=0.999999 / err=2.79e-4`**，Layer 3/12/17/23 全部 `err ≤ 2.9e-3`。另外抓出两个纯 fp16 精度限制（非算子 bug）：① Layer 0 小范数 `embed`（`sumsq≈0.28`）使 attention 里的 fp16 舍入在 MLP RMSNorm 被放大（vs fp32 `1.95e-2`，vs fp16 参考 `8.5e-4`）；② Layer 21 prefill 第 0 token 第 62 维发生巨激活抵消（`1718 + (-1675) ≈ 44`），`fp16` 末位 `1 ulp` 差相对抵消后结果放大到 `5.77e-2`（相对抵消前仅 `1.74e-3`）。阶段 2 引入 `VU` fp32 模式后移除 `1/16` 临时缩放。
- **token/位置依赖地址静态烘焙**：嵌入行、KV cache 位置、RoPE cos/sin 偏移全部编译期烘焙进 DMA descriptor；间接寻址留 v0.3。
- 16×16 阵列在 M=1（decode GEMV）浪费 15/16 lane → H3.5 决策。
- **沿 major 维（列）归约无独立模式**：没有驱动算子。两条不改 ISA 的绕法——ones@src（伪装成 MATMUL 的 K 循环，烧 MAC 阵列）与逐行累加（烧 SIMD），周期账与精度差见 docs/spec/isa.md 文末"已知限制"。
- int8 量化后置：fp16 全链路对拍通过之后再上。

## 6. 下一步（H3.1 剩余）

1. ~~跑 §3.2 down_proj K 分块精度实验~~ —— 已完成（PASS：err=6.9e-4 → fp32 ACC 延到 v0.3）。
2. ~~确认 §4.1 / §4.3 两个契约问题~~ —— 已确认（扩 ACT kind；MATMUL 加 transA/transB）。
3. 冻结 ISA v0.2：ODS + spec + "v0.1→v0.2 每条变更的驱动算子"对照表（变更清单见 §4 表，已收敛）。REDUCE 的编码与数值合同已定（§4.4；docs/spec/isa.md §7 与 docs/spec/accuracy.md 已同步）。

## 7. 架构对照：NVDLA 抄什么、不抄什么（业内对齐的边界）

> 原则：**基础设施工程实践对齐 NVDLA（资料为 2026-09 核实，见 Git 历史版 `rtl-plan` §2.1），算子集对齐 LLM 时代，数据流自主决策**。不做 NVDLA 复制——它是 2017 年的 CNN 推理引擎，算子集恰好是反面教材。

### 7.1 NVDLA 支持 LLM 推理吗——不支持，且不是修补能救的

- 数据通路全为卷积而生：CDMA → CBUF（512KB 多 bank 缓冲）→ CMAC（卷积 MAC 阵列，权重窗口驻留、特征流过）→ CACC → SDP（逐元素 bias/activation/scale）→ PDP（池化）/ CDP（LRN）+ BDMA；
- **没有 GEMM 指令**：无任意 M/N/K 矩阵乘、无 transA/transB、无 batched GEMM（1×1 conv 只能凑合算矩阵向量）；
- **没有 REDUCE**（无 rowwise max/sum）→ softmax/LayerNorm 在片上做不了；SDP 的 LUT 只覆盖逐元素 sigmoid/tanh/LRN 类函数；
- int8/fp16、纯推理（无训练反传）；KV cache、批量注意力这些概念不存在。
- 后果：LLM 的每个主力算子它要么缺、要么要靠 1×1 conv 仿射 + CPU 兜底的 hack（学界有演示性工作，工程不可用）。NVIDIA 自己的数据中心 LLM 推理走 GPU，DLA 的产品定位是边缘 CNN 感知（Drive 等）。
- **对本项目的意义**：NVDLA 是"架构被工作负载时代抛下"的活标本——2017 年设计时 CNN 即全部，LLM 时代的主力算子一个都没有。EclipseNPU v0.2 恰好反着长：MATMUL 一等公民、REDUCE、broadcast、transA/transB、KV 静态烘焙——这些是 NVDLA 没有的，也是"不复制它"的实质内容。

### 7.2 抄（基础设施工程实践，对齐）

| 机制 | NVDLA 做法 | 我们的对应 |
| --- | --- | --- |
| cmodel/RTL 对拍 + testbench 比对 | 仓库三件套：RTL + Cmodel + testbench | `docs/spec/hardware.md` §5.2 Verilator 功能对拍 |
| bank 化片上缓冲 | CBUF 512KB 多 bank 喂 CMAC | R2 的 bank 化 SRAM；SRAM 容量同为 512KB |
| 非线性 LUT：表驻片上 RAM、软件加载、硬件线性插值 | SDP/CDP LUT：X 65 项 + Y 257 项、16bit/项、指数/线性模式、越界斜率外推、统计计数器 | ACT{EXP...} + h3-plan §7/§8；两级 hybrid 是 v0.3 精度不够时的后手 |
| RISC-V 子系统 | NV_SMALL（SiFive Freedom），做配置/监控——控制，不算子 | 暂无；v0.3 用极简标量寄存器做循环/偏移控制 |
| 硬件统计计数器 | LUT hit/miss 计数寄存器 | `docs/spec/hardware.md` §4 的 `perf_*` 计数器 |
| 边界行为写进合同 | LUT underflow/overflow 斜率寄存器 | accuracy.md 的 subnormal/溢出条款（同精神） |

### 7.3 不抄（算子集/数据流——时代局限 + 有意差异）

| NVDLA 的做法 | 为什么不抄 | 我们的对应 |
| --- | --- | --- |
| 卷积中心整套流水（CDMA/CBUF/CMAC/PDP/CDP） | 主线无卷积 | 全部不建；CNN 是可选项，LLM 跑通后按兴趣 |
| 无 GEMM/REDUCE/transpose | LLM 主力算子缺位 | MATMUL 一等公民、REDUCE{MAX,SUM,SQUARE_SUM,ARGMAX}、transA/transB（§4.3/§4.4） |
| host 直配寄存器、算子库形态、编译器弱 | 长尾算子痛苦、融合受限——正是我们自己公司的日常 | linalg 入口 + 编译器生成一切 |
| weight-stationary 阵列（权重驻留 MAC 单元） | 阵列内权重广播网络复杂 | output-stationary 16×16（`docs/spec/hardware.md` §3.4 敲定），权重复用靠 DMA tiling |

### 7.4 LLM 时代业内有、我们还没有的（记录成决策点，不慌）

| 项 | 业内状态 | 我们的决策点 |
| --- | --- | --- |
| decode M=1 GEMV 模式 | 专设瘦矩阵/行广播路径 | H3.5 波形量化决策（§5、`docs/spec/hardware.md` §3.4） |
| 权重流式带宽（LLM 推理是 memory-bound，权重 DMA 是主角）+ int8/W4 量化 | LLM 推理标配 | H4 roofline 出数字；int8 后置已记录 |
| 大片上 SRAM | LLM 芯片 MB 级（Groq LPU 百 MB 级、TPU VMEM 几十 MB） | 512KB 靠 tiling 兜底——写进 roofline 叙事，是故事不是缺陷 |
| 互联/多卡 | 规模化推理标配（NVLink/ethernet） | 远期可选项（roadmap 已记）；岗位 gap 用 DeepEP/NCCL 阅读线补 |

## 8. v0.2 定稿（2026-12）：逐条兑现与延后

ISA v0.2 冻结的每一条，到这里给一个"落了没有、证据在哪"的结论。以后改 ISA 先看这张表。

### 8.1 已兑现

| 变更 | 证据 |
| --- | --- |
| `ELEMENTWISE_SUB/MUL/DIV` + rhs 读模式（`rhsBlk`/`rhsStride`） | 四个 op + 广播 13 个 e2e case（row/col/blk）；`EwiseParam` 参数纯从 shape 推 |
| `ACT kind = EXP/RSQRT` | e2e 0 ulp（金标准 = fp64 舍入到 fp16）；cycle 走 SFU 档 |
| `MATMUL` 的 `transA/transB` | cmodel/emit 早就有；**编译器 2026-12 第一次生成 `transB=1`**（attention 的 `QKᵀ`，`GenericMatmulLowering`）。`transA` 的 linalg 形式仍未接 |
| `REDUCE{MAX,SUM,SQUARE_SUM,ARGMAX}` | 前三个 ✅；ARGMAX 双输出（值 fp16 + 索引 u32）+ `linalg.index`/`cmpf`/`select` 双输出 generic 识别；golden 与编译器版对拍、值逐位、索引零错 |
| `ACT kind = SILU` | **编译器也认了（2026-12）**：`x/(1+exp(-x))` 和 `x*(1/(1+exp(-x)))` 两种 generic 写法 → `eclipse.act kind=silu`；e2e `act_silu_{16,128}` 对 fp64 参考 **0 ulp**；lit `act_silu.mlir`（顺带验证 relu 不会被误认） |
| `DDR` 扩到 2GB | `DDR_SIZE=0x80000000`，基址 `0x40000000` |
| attention = 组合 pattern | 单头 + causal mask、多头 + GQA（`kv = q // g` 写进 affine map）；对拍 torch cos 0.999997 |

### 8.2 已冻结、未实现（不阻塞 H4，按触发条件再做）

| 项 | 状态 | 触发条件 |
| --- | --- | --- |
| `DMA_LOAD_ASYNC + WAIT tag` | 编码冻结，编译器/模拟器都不支持 | 模拟器升级到事件驱动（v0.3）时一起做——串行记账表达不了 overlap，先做没意义 |
| fp32 ACC + MOVER | 未做 | 跨 K 块精度不够（现在实测 6.1e-4 < 1e-2，够用） |
| GATHER（嵌入/间接寻址） | 未做 | 逐行 DMA 不够快，或者出现非连续访问 |

| int8 / W4 量化 | 未做 | H4 的 roofline 出数字之后 |

### 8.3 一句话小结

v0.2 冻结的 op 集**全部兑现、没有一条是"设计了但用不上"的**：三算子（matmul / reduce+argmax /
attention）把每一类指令都至少驱动了一次；剩下的唯一缺口 SILU 也在 2026-12 补进编译器，
SwiGLU 现在可以直接用 `ACT{SILU} + ELEMENTWISE_MUL` 表达。
