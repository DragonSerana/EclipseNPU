# 数值精度合同（Accuracy）

## v0.1：fp16 误差模型

MATMUL 语义：fp16 输入 → fp32 块内累加 → fp16 写回。
K 分块接力（accumulate=1）时，每块边界多一次 fp16 舍入。
v0.2 由 fp32 ACC 区消除，v0.1 接受并量化。本文档给对拍容差 1e-2 一个出处。

### 误差来源

1. 输入量化：A/B 存 fp16 舍入一次，≤ 2^-11（RNE，0.5 ulp）。
2. 块内 fp32 累加：fp16×fp16 的乘积在 fp32 中精确（11×11 < 24 位），
   累加每步舍入 ~2^-24，K ≤ 1024 累积 ~1e-6，相对写回舍入可忽略。
3. 写回舍入：块内和 fp32→fp16，一次，≤ 2^-11。
   我们的 SRAM 小，每块结果必须落回 fp16 腾地方；PyTorch 的 fp32
   累加器不落地，一直算到最后才舍入——这就是跨块误差的根源。
4. 跨块接力：每块一次写回，误差独立无偏，按 √N 随机游走累积。

### 与 golden 的合理误差

- 单块 ~2^-11 ≈ 5e-4；分 N 块 ≈ √N × 5e-4（K=128 分 4 块 ≈ 1e-3）。
- 容差 1e-2 覆盖 5 倍以上余量。
- 即使不分块，与 PyTorch 也逐位不齐（见下），容差不能拍死。

### 为什么浮点对不齐：结合律不成立

fp32 加法每步都舍入到 23 位尾数。IEEE754 加法满足交换律
（a+b == b+a，舍入对称），但不满足结合律：(a+b)+c 与 a+(b+c)
中间结果的舍入位置不同，结果可能不同。cmodel 按 m,n,k 顺序逐项加，
cublas 用分块/树形归约，求和顺序不同 → 末位 ~1e-7 量级差异，
比 fp16 写回小三个数量级，可忽略但永远存在。

### 实测验证

| 分块数 | 理论 √N×5e-4 | 实测 max rel err（vs torch fp16，默认） | 实测 max rel err（vs fp64，附录） |
|---|---|---|---|
| 1 | 5e-4 | ≈6.1e-4 | 3.0e-4 |
| 2 | 7e-4 | ≈6.1e-4 | 3.9e-4 |
| 4 | 1e-3 | ≈6.1e-4 | 5.8e-4 |
| 8 | 1.4e-3 | ≈6.1e-4 | 8.4e-4 |

默认对拍口径是 torch fp16（`matmul_check.py` 的 golden 路径）。
torch fp16 各档均约 6.1e-4——最大误差元素固定在一个近相消元素上
（golden 接近 0、中间项大），由 fp32 求和顺序主导，对分块数不敏感；
fp64 列作为附录，用于观察跨块舍入的实证，实测按 √N 增长但低于理论，
符合"RNE 无偏、随机游走"的预期（理论取 0.5 ulp 上界）。

参考选两个：fp64 真值（cmodel 自身误差）与 PyTorch fp16
（对拍目标误差，PyTorch 写回 fp16 也有自己的舍入）。

## v0.2 规划

- fp32 ACC 区上线后跨块不再经过 fp16，v0.1 第 4 条作废。
- int8 量化：权重/激活量化误差、per-tensor/per-channel 精度预算，
  待 H3 ops-audit 后补充本节。

## v0.2：超越函数（ACT 的 EXP/RSQRT/SILU）

### 建模约定（cmodel 当前口径）

cmodel 的 ACT 分支用 libm 等价实现在 **fp32** 下计算、写回 fp16 时舍入一次。
**硬件 LUT / 多项式逼近的误差不在本模型范围内**——功能模型必须是可信基准，否则
对拍出问题分不清"编译器错"还是"SFU 近似"。硬件的精度由下面的精度类约束。

精度类（ISA v0.2 合同，写进 docs/spec/isa.md）：

- 参考真值 = **fp64 计算后正确舍入到 fp16**（不用 torch 当真值，版本/后端会漂移；
  torch 只是对拍对象）；
- normal 域：与真值相差 **≤ 1 ulp**（等价于相对误差 ≤ 2^-10）；
- subnormal 域：相对误差无定义（次正规的 ulp 相对值巨大），按绝对误差或明确 flush 行为写死；
- 溢出：exp 的大正数输入按 IEEE 产生 **inf**（不饱和到 65504）。

### LUT 算法实验（scripts/lut_experiment.py）

输入**穷举所有有限 fp16 取值**（不是随机采样）；判据是"与 fp64 真值正确舍入到
fp16 后差几个 ulp"。fp16 half-ulp = 4.883e-04。

EXP：`e^x = 2^(x·log2e) = 2^n·2^f`，f∈[0,1)，`2^f` 均匀 LUT + 线性插值；
插值相对误差 ≈ 0.06/N²（实测与先验吻合）。

| N | fp32 max rel err | fp16 逐位匹配率（正规域） | max ulp 差 |
| --- | --- | --- | --- |
| 32 | 5.906e-05 | 95.8123% (1569/37467) | 1.00 |
| 64 | 1.507e-05 | 98.8950% (414/37467) | 1.00 |
| 128 | 3.909e-06 | 99.7117% (108/37467) | 1.00 |
| 256 | 1.379e-06 | 99.9386% (23/37467) | 1.00 |

RSQRT：`x = m·2^(2k)`、m∈[1,4)，`1/√m` 均匀 LUT + 线性插值，再 1 次牛顿迭代。

| N | fp32 max rel err | fp16 逐位匹配率（正规域） | max ulp 差 |
| --- | --- | --- | --- |
| 32 | 8.946e-07 | 100.0000% (0/31743) | 0.00 |
| 64 | 1.242e-07 | 100.0000% (0/31743) | 0.00 |

RSQRT 对照，不做牛顿（只查表）：

| N | fp32 max rel err | fp16 逐位匹配率（正规域） | max ulp 差 |
| --- | --- | --- | --- |
| 32 | 7.530e-04 | 72.7215% (8659/31743) | 2.00 |
| 64 | 1.967e-04 | 93.2458% (2144/31743) | 1.00 |
| 128 | 5.032e-05 | 98.6454% (430/31743) | 1.00 |
| 256 | 1.274e-05 | 99.8551% (46/31743) | 1.00 |

### 结论

1. **EXP 在 N≥32 就满足 ≤1 ulp**（N=32 的 fp32 误差已比 half-ulp 低一个数量级）。
   N=256 时 fp32 舍入底噪（~1.4e-6）接管，继续加表无收益。
2. **不是"逐位免费"**：LUT 误差虽远小于 half-ulp，但落在舍入边界附近时仍会差 1 ulp——
   N=64 时约 1.1% 的输入差 1 ulp。合同应写"**≤1 ulp**"，不是"逐位相同"。
3. **RSQRT 必须带 1 次牛顿**：只查表时 N=32 的 max ulp=2、N=64 时 6.8% 差 1 ulp；
   加牛顿后穷举域内逐位一致（max ulp=0）。
4. **冻结建议**：EXP 取 N=64（表 65×2B=130B），RSQRT 取 N=64 + 1 牛顿。
   两者都在 fp16 精度类内，表体积可忽略。
5. SILU = `x/(1+e^{-x})`，精度由 EXP 传播，**不需要单独的表**。
6. `ELEMENTWISE_DIV` 的"rcp 近似 + 牛顿"是同策略的下一步，v0.2 先用 libm 占位，
   算法冻结后再补本节数据（不阻塞三算子）。

### e2e 实测：ACT 链路已接上回归

ACT 从 `linalg.exp` / `linalg.rsqrt`（具名 op）和 relu 的 `linalg.generic`
（body 是 `maximumf(x, 0)`）降到 `eclipse.act`，case 在
`tests/e2e/act_{relu,exp,rsqrt}_{16,128}.mlir`。输入随机生成，**exp 故意铺满 ±12**：
负端 exp(-12)≈6.1e-6 落进次正规，正端 exp(12)≈1.6e5 溢出——一次同时压到
"渐进下溢"和"溢出变 inf 不饱和"两条边界。判据用上面的契约参考（fp64 计算 + RNE
到 fp16）比 max ulp，并要求 inf/NaN 逐个对得上（不能靠 ulp 蒙混溢出）。

| case | n | 溢出为 inf | 次正规 | max ulp | 特殊值失配 | cycle |
| --- | --- | --- | --- | --- | --- | --- |
| act_relu_16 / 128 | 256 / 16384 | 0 | 0 | 0 | 0 | 66 / 2208 |
| act_exp_16 / 128 | 256 / 16384 | 15 / 644 | 28 / 1620 | 0 | 0 | 80 / 2600 |
| act_rsqrt_16 / 128 | 256 / 16384 | 0 | 0 | 0 | 0 | 80 / 2600 |

**结论**：libm 占位实现（fp32 算完舍一次）在随机输入上**逐位一致**（max ulp = 0），
离合同允许的 1 ulp 还差一整档。这张表同时是 cmodel 切到 LUT（三步走的第 3 步）之后
的回归基线：允许掉到 1 ulp，不允许超过。

> 口径提醒：`tools/verify.py --act` 的 ulp 判据是 ACT 专属的；matmul/ewise 仍用
> 全局归一化的 `max rel err < 1e-2`，两者不是一个东西，别混看。

## v0.2：EWISE 的 rhs 读模式（广播）

不广播时 `rows'=rows`、`cols'=cols`，`s(i)=i`，和 v0.1 一字不差。三种广播形态的
`(cols, rhsBlk, rhsStride)`（输出元素数是 `rows*cols`，不再单独存 `n`）：

| 形态 | 输出 | rhs | `cols` | `rhsBlk` | `rhsStride` | e2e case |
| --- | --- | --- | --- | --- | --- | --- |
| 无广播 | `[seq,896]` | `[seq,896]` | 896 | 896 | 896 | `ewise_mul_128` |
| 行广播（RMSNorm gamma） | `[seq,896]` | `[1,896]` | 896 | 896 | **0** | `ewise_bcast_row_128` |
| 列广播（inv_rms / softmax 减 max） | `[seq,896]` | `[seq,1]` | 896 | **1** | **1** | `ewise_bcast_col_128` |
| 块重复（RoPE cos/sin） | `[seq, 14*64]` | `[seq,32]` | 896 | **32** | **32** | `ewise_bcast_blk_128` |

实测（`tests/e2e/ewise_bcast_*`，128×128 方阵 + 一个 32×128 非方阵，含一个 DIV case）：
**cosine = 1.000000、max rel err = 0，逐位一致。**

两个容易踩的点：

1. **128×128 是方阵**，所以"按行列长度自动推断广播方向"这条路走不通
   （`[1,N]` 和 `[M,1]` 长度相同）。必须靠 shape 里那个 size-1 维显式区分。
   e2e 特意用方阵压这条。
2. **`hazard_check` 的 rhs 读范围不能按 `n*2` 算**：行广播时 rhs 只占
   `rhsBlk * 1 * 2` 字节，按 `n*2` 会多读 32KB，直接盖到后面的 dst buffer，
   报出假阳性（假阴性同理）。

## v0.2：REDUCE 的数值合同

归约是第一条**结果依赖执行顺序**的指令：前面的 MATMUL/ELEMENTWISE/ACT 都是逐元素或
固定累加序，只有归约的加法不满足结合律、ARGMAX 还要吐索引。所以这里既有精度合同，
也有语义合同（tie/NaN），两者都必须写死——业内四家的分歧全在这两点上。

### 宽度：指令内 fp32 累加器

cmodel 语义：**累加器 fp32，只在写回时舍入一次 fp16**。顺序按 kind 分两层钉：

| kind | 钉什么 |
| --- | --- |
| SUM / SQUARE_SUM | 顺序会影响末位，所以钉的是**精度类 + 确定性**：同一实现同一输入逐位一致，不同实现的相对误差 ≤ 1 ulp。cmodel 用顺序折叠（实测 vs fp32 二叉树：最大相对差 1.27e-7，舍入到 fp16 后 4000 行里只有 1 行差 1 ulp） |
| MAX / ARGMAX | **只钉结果**，与顺序无关：NaN 传播、±0 取 +0、tie 取第一个（索引最小） |

真实数据通路是"每 lane 按 mod 128 分组顺序累加 + 7 级跨 lane 树"（见
docs/notes/knowledge/microarch.md）。合同**不钉这个顺序**——钉死等于把微架构写进 opcode
语义，和本节 ACT 的分层一个道理。

实测（896 个元素 × 2000 组随机输入，与 fp64 真值的 max 相对误差）：

| 累加方式 | 实测 rel err |
| --- | --- |
| 顺序 fp16 | **1.9e-2** |
| 二叉 fp16 | 1.1e-3 |
| 二叉 fp32 | **1.1e-7** |

顺序 fp16 直接爆掉 1e-2 对拍容差——这不是理论最坏情况，是随机输入下的实测。
（昇腾的 `ReduceSum` 就走这条路：文档明写"两两相加超过 65504 就存 65504"，靠饱和兜底。
我们取 fp32 累加器 + 溢出按 IEEE 产生 inf，不学饱和——饱和是静默错，inf 是可见错。）

**这个累加器是指令内部的**，不是 v0.3 的 fp32 ACC + MOVER：后者是跨指令、放在内存里的
累加区（给 MATMUL 的 K 分块接力用），前者 ISA 不可见。两者别混。

### 语义：tie / NaN / ±0 / 溢出

- **tie**：多个相同最值时返回**第一个**（最小索引）。numpy / torch / 昇腾 / JAX /
  Triton（`tie_break_left=True` 默认）一致。跨块合并后仍必须是"第一个"，否则合并顺序
  会偷偷改变结果。
- **NaN 获胜**：只要求最大值出现在 NaN 上（NaN 视为最大），ARGMAX 返回第一个 NaN 的
  索引。实测 numpy 与 torch 一致：`argmax([1,nan,2])=1`、`argmax([2,nan,2])=1`、
  `argmax([nan,1])=0`；JAX 的 `_argmax` 源码就是 `pick_op_val = gt(op,acc) | ne(op,op)`。
  理由：LLM 里 NaN/inf 只可能来自出错，忽略 NaN 的 ISA（ARM 的 `FMAXNMV`、不带 `.NaN`
  的 PTX `redux.sync`）会把错误藏起来，还让 max 和 argmax 的结果对不上。
- **±0**：有 `+0` 就取 `+0`，全是 `-0` 才得 `-0`（PTX 的 "`+0.0 > -0.0`"、ARM 的
  "negative zero compares less than positive zero"）。`SUM` 不需要这条特判，IEEE 加法
  本身定义了；`ARGMAX` 的**值**输出与 `REDUCE_MAX` 同规则。
- **和 numpy 的一个已知差异**：`np.max([-0.0, +0.0])` 给 `-0.0`（它 reduce 时相等就保留
  第一个），我们给 `+0.0`；索引两边都是第一个。只有值输出的符号位不同，对拍时别当 bug。
- **溢出**：SUM/SQUARE_SUM 的 fp32 累加和超出 fp16 上限时，写回按 IEEE 舍入到 inf，
  不钳位饱和。
- **参考真值**：与 ACT 一致，fp64 计算后正确舍入到 fp16；ulp 判据随 H3.2 的 cmodel
  实现一起定（回归基线同 ACT 的"允许 1 ulp，不允许超过"）。

### 业内参照（为什么合同要写这么细）

- **PTX `redux.sync`**：整数 add/min/max 从 PTX 7.0 就有，**fp32 只给 min/max**
  （PTX 8.6 / sm_100a），没有 fp32 add——min/max 满足结合律，硬件随便什么树序结果都
  一样；浮点加法不满足，硬件自己定顺序等于结果不可复现。且带 `.abs` `.NaN` 两个
  限定符，NaN 语义白纸黑字（带 `.NaN`：任一 NaN → canonical NaN；不带：只用非 NaN 值，
  全 NaN 才返回 NaN）。
- **RISC-V V**：`vfredosum`（ordered）与 `vfredusum`（unordered）两条并列，把"性能换
  确定性"显式交给编译器选；`vredmax/vredmin` 有，argmax 没有。
- **ARM SVE**：`FADDA`（strictly-ordered）与 `FADDV`；max 拆成 `FMAXV`（NaN 传播）与
  `FMAXNMV`（忽略 NaN）两条，"NaN 怎么办"在真实 ISA 里是要占一条指令的。
- **昇腾**：`ReduceMax/WholeReduceMax` 用 `calIndex` 决定要不要索引、`ReduceOrder`
  决定 `[值,索引]` 还是 `[索引,值]`；索引**按 dst 的数据类型存**，于是被迫限制
  "fp16 输入时索引最大 65535"；tie 取第一个。我们的 vocab 151936 正好踩死这条，
  所以索引定 u32。


## v0.2：attention（H3.3）

### 口径

- 单头，`seq=128`，`head_dim=64`；输入 `Q/K/V [128,64]` fp16，`mask [128,128]` fp16。
- `scale = 1/sqrt(64) = 0.125` **折进 Q 的输入**（生成测试数据时就乘），不占一条指令；
  0.125 是 2 的幂，fp16 里精确，乘法不引入新误差。
- `mask` 是 causal 掩码：上三角（不含对角线）为 `-inf`，其余 0。加在 REDUCE MAX **之前**，
  `-inf + x = -inf`、`exp(-inf) = 0`，不需要额外分支。`-inf` 用 fp16 的 `0xFC00` 表示。
- 参考：**torch fp16 运算链** `softmax((Q @ K^T) + mask) @ V`（`Q @ K^T` 走 fp16 矩阵乘、
  内部 fp32 累加；softmax 内部 fp32、写回 fp16）。不用 `F.scaled_dot_product_attention`：
  它是融合 kernel，数值路径随版本/后端漂移。
- 容差：`cos ≥ 0.999`，归一化 max rel err `< 1e-2`（与 matmul 同一口径）。

### 误差来源与实测

链上每个中间量都按 ISA 的粒度写回 fp16（S、S+mask、S−m、P、P̃ 各一次舍入），
`REDUCE` 内部 fp32 累加、只在写回时舍入一次。所以相对 matmul 多了 3～4 次 fp16 舍入，
但都在 `2^-11 ≈ 5e-4` 量级。

实测（seed=0，`tools/accuracy_check.py --filter attention`）：
`cos = 0.999995`，归一化 max rel err `4.96e-4`，约为容差的 1/20。

### 性能线：实测 87.3%，**仍没达到 90% 的判据**

| 版本 | cycle | 说明 |
| --- | --- | --- |
| 手写 golden（`tests/golden/attention.easm`） | 14296 | 中间量全留 SRAM；两个 MATMUL 各一条指令（K=64 / K=128） |
| 编译器版（`tests/e2e/attention_128.mlir`） | 16376 | 逐 op lowering；tile 由 SRAM 预算定（K=64 / K=128，各一条 MATMUL） |

tile 规划落地后编译器版从 16696 降到 16376，比值 `14296 / 16376 = 87.3%`（原来 85.6%）。
剩下的 2080 拍基本就是一项：

- **Pn 必须落一次 DDR**：softmax 的输出被 PV 的 MATMUL 按 tile（列切片）读，
  `eclipse-elide-copies` 只能消"整块 store → 整块 load"的往返，切片的读消不掉；
  store 32KB（1040）+ 8 次 tile load（1152）≈ 2192 拍。

结论：这 2.7 个点的差距**不是 cmodel 或数值问题，是融合**——切片的读只有"生产者留在 SRAM、
消费者直接读"才能消，那是 H3.5 的 SRAM 编排。**不为了让判据好看去改 golden 的调度**：
golden 是"手写能到多好"的规格书，不是"照着编译器写"的作业。

## v0.2：H3.5 单层 attention 块（decoder layer 的 attention 半边）

### 范围与形状

`RMSNorm → QKV 投影 → RoPE → GQA attention（causal）→ 输出投影 → 残差`，即一个 decoder layer
的 attention 侧全部内容（MLP 侧另算）。Qwen2.5-0.5B 的超参：`hidden=896`、14 个 Q 头、2 个 KV 头、
`head_dim=64`、`eps=1e-6`、`rope_theta=1e6`；`scale=0.125` 在权重转换时折进 `Wq`。

### 口径（H4 沿用）

- **参考 1（逐算子 fp16）**：`tools/layer_attn_check.py` 的 `ref_step`，镜像 ISA 的每一步
  （matmul 走 fp32 累加再舍 fp16；ewise/reduce/act 每步独立舍 fp16）。用来抓实现 bug。
- **参考 2（fp32 真值）**：同脚本的 `fp32_ref_step`，全程 fp32 不模拟逐算子舍入。用来验数学。
- **容差**：`cos ≥ 0.999`，归一化 max rel err `< 1e-2`（沿用全局口径）。
- **KV cache**：写入的 K/V 行要求与参考**逐位相等**（不是容差）；已存在的旧行要求**不被改动**。
- 实测（seed=0）：

| 步骤 | 参考 1 cos / err | 参考 2（fp32）cos / err | cycle |
| --- | --- | --- | --- |
| prefill（8 token，pad 到 16） | 0.999997 / 9.44e-4 | 0.999995 / 1.26e-3 | 413743 |
| decode 第 1 步（pos=8） | 1.000000 / 7.95e-4 | 0.999999 / 1.06e-3 | 391093 |
| decode 第 2 步（pos=9） | 1.000000 / 6.19e-4 | 1.000000 / 7.74e-4 | 391093 |

### 实现约定（影响以后 H4 的复现）

- **布局桥**：QKV 投影的输出是 **head-major** `[heads, seq, 64]`（不是 HF 的 `[seq, 896]`）：
  batched matmul 的 lhs 不带 batch（所有头共用同一份 `x`），由 lowering 直接写到 head-major；
  `o_proj` 用"跨 batch 求和"的 matmul `Σ_h O_h @ Wo_h` 一次得到 `[seq, 896]`。**全链路不需要 transpose**。
- **RoPE 折进投影**：`W_swap = W @ P`（`P` 是 `rotate_half` 的置换矩阵，−1 在上半），
  于是 `rotate_half(q) = x_norm @ (Wq @ P)`；再 `Q*cos + Q_swap*sin`。cos/sin 由宿主按位置算好，
  以 `[heads, seq, 64]` 传入（按头复制）。代价是 Q/K 投影算两遍。
- **RMSNorm 的缩放**：kernel 里 `t = sumsq + 896*eps`、`inv = rsqrt(t)`、`y = x*inv*gamma_s`；
  对 `1/√(mean+eps)` 来说 `gamma_s = gamma * √896`（`gamma_s` 由权重转换算好，**不是** `gamma/√896`）。
- **16 对齐**：matmul 要求 `K % 16 == 0`。prefill 的 8 个 token 和 decode 的 1 个 token 都 pad 到 16 行；
  padding 行用有限值的 mask（不会全 −inf），输出忽略。decode 的 KV 只算/只写一行
  （从 `x_norm` 第 0 行切），绕开 `[heads,1,1]` 的 2 字节批步长破坏 DMA **16B 地址对齐**的问题。
- **KV cache 写**：cache `[2,16,64]` 是 in/out 参数；K 的 RoPE 结果与 V 投影的 dst 是 cache 第 `pos` 行
  的 `memref.subview`（strided），DDR 地址按 subview 链算。写入后 hazard 检查器要求 store→load 有 fence。

### 已知限制

- 8 token 的 prefill 被 pad 到 16（算力浪费约一半）；这是 `K%16` 的编译器约束，不是硬件 padding 优化。
- 单层 attention 块的输入输出固定是 `[16,896]`（padding 行参与计算，结果忽略）。
- 还没与 MLP 块拼成完整一层；权重转换目前是 `layer_attn_check.py` 里的雏形（`W_swap`/`gamma_s`/cos-sin 表）。
- 这份 cycle 是逐 op lowering 的串行账，没有任何融合/流水；不能拿来跟手写 golden 比。

## v0.2：H3.5 单层 MLP 块 + 整层（attention 块 + MLP 块）

### 范围

SwiGLU 的 MLP 半边：`RMSNorm → gate/up 投影 → SILU → 逐元素乘 → down 投影 → 残差`，
`hidden=896`、`intermediate=4864`。`tests/e2e/layer_mlp.mlir`，输入输出 `[16,896]`
（prefill 的 8 个 token、decode 的 1 个 token 都 pad 到 16 行）。

### 口径（沿用 attention 节）

参考两份：逐算子 fp16（`tools/layer_mlp_check.py` 的 `mlp_ref_fp16`）与纯 fp32 真值（`mlp_ref_fp32`）；
容差 `cos ≥ 0.999`、归一化 max rel err `< 1e-2`。

实测（seed=0）：

| 测试 | fp16 参考 cos / err | fp32 真值 cos / err | cycle |
| --- | --- | --- | --- |
| MLP 块 prefill | 0.999993 / 1.51e-3 | 0.999996 / 1.63e-3 | 1658907 |
| MLP 块 decode | 0.999999 / 1.01e-3 | 0.999999 / 1.26e-3 | 1658907 |
| 整层 prefill（attn+mlp） | 0.999998 / 1.22e-3 | 0.999999 / 1.22e-3 | 413743 + 1658907 |
| 整层 decode1 | 0.999999 / 1.20e-3 | 0.999999 / 1.20e-3 | 391093 + 1658907 |
| 整层 decode2 | 0.999999 / 1.48e-3 | 0.999999 / 9.85e-4 | 391093 + 1658907 |

整层 = `tests/e2e/layer_attn_{prefill,decode1,decode2}.mlir` 的输出接
`tests/e2e/layer_mlp.mlir` 的输入，由 `tools/layer_check.py` 顺序跑两个 kernel；
KV cache 行仍逐位一致、旧行不变。

### 实现约定

- **当前是两 kernel**（attention 块、MLP 块各自编译，宿主把前者的输出喂给后者），还不是单 kernel 融合。
- MLP 没有位置/缓存依赖：prefill 和 decode 共用同一个 kernel；decode 只比第 0 行。
- gate/up 投影在 M=16 时 `N=4864` 整块放得进 SRAM 预算（tileN=4864、tileK=16，56 个 K 块）；
  down 投影 tileN=896、tileK=128（38 个 K 块）。
- **编译器侧的两个修复**（MLP 的大 tile 才暴露出来的）：
  - `elide-copies` 把 load 的 dst 换成生产者的 SRAM buffer 后，dealloc 要跟着挪到最后一次使用之后
    （并删掉被 RAUW 重定向的 dealloc，避免同一块 buffer 被 dealloc 两次）；否则 512KB 的 SRAM
    会被一堆"死不掉"的 152KB tile 吃光。
  - `EclipseAllocate` 的空闲区间要合并相邻/重叠的区间：碎片会让"总量够、但没有连续块"的大 tile 分配失败。

### 已知限制

- 整层仍是两个 kernel、逐 op lowering：没有单 kernel 融合、层内 SRAM 编排、分算子 cycle 拆解。
- 权重转换工具仍是脚本里的雏形（`W_swap`/`gamma_s`/`Wg,Wu,Wd` 的 fp16 布局/cos-sin 表）。
- 这个 `[16,896]` 的 padding 约定继续沿用（padding 行的输出忽略）。


---

## v0.3：数值合同补充

> v0.1 / v0.2 的核心容差口径（矩阵/向量/单层 `cos ≥ 0.999`、`max rel err < 1e-2`，超越函数 normal 域 `≤ 1 ulp`，KV Cache 逐位一致）在 v0.3 全部保持不变，**不放宽任何容差**。以下补充 v0.3 新增硬件能力对应的数值规则。

### 1. `L0C` fp32 累加与 `FIXPIPE_STORE`
- **跨 K 块零 fp16 舍入**：`MATMUL` 输出始终驻留在 `L0C`（fp32），跨 K 块累加（`MM_ACCUMULATE = 1`）先预加载旧 `L0C` fp32 值，再按 `k = 0..K-1` 顺序做 `fp16 × fp16 + fp32`（RNE），彻底消除 v0.1 第 4 条跨块 fp16 舍入随机游走误差；CModel 严格对齐该预加载 + 顺序累加次序。
- **`FIXPIPE_STORE` 融合与写回**：
  - `FIXPIPE_BIAS_EN = 1` 时，按 `FIXPIPE_BIAS_FP32` 读取 `fp16`（先精确拓宽为 fp32）或 `fp32` 的 bias，再与 `L0C` fp32 值做一次 IEEE 754 RNE 加法；
  - `FIXPIPE_RELU_EN = 1` 时，在 fp32 阶段执行负数置 `+0.0`（NaN 保持）；
  - 最后按 `DST_DTYPE` 写回 `UB`：`FP16` 做一次 IEEE 754 RNE 舍入（溢出产生 `inf`），`FP32` 原样写回不舍入。

### 2. `VU` fp32 模式、`CAST` 与 `REDUCE` 混合输出
- **`CAST`**：`fp16 → fp32` 精确无损（保留 NaN/±0/±inf）；`fp32 → fp16` 按 IEEE 754 RNE 舍入，溢出产生 `inf` 不饱和。
- **`VU` fp32 模式（`ELEMENTWISE_* / RELU / EXP / RSQRT / RCP / REDUCE`）**：直接读取与写回 4B fp32，内部无额外 fp16 舍入；`EWISE_IMM_EN = 1` 时立即数本身即 fp32 位模式，直接参与计算。
- **`REDUCE` 混合精度**：`SRC_DTYPE` 与 `DST_DTYPE` 可独立选 `fp16 / fp32`（如 `fp16` 输入、`fp32` 输出直接喂给后续 fp32 RMSNorm/Softmax），归约内部始终 fp32，仅当 `DST_DTYPE = FP16` 时在写回端做一次 RNE 舍入。NaN 获胜、`+0.0 > -0.0`、并列取最小索引的合同不变。

### 3. `SFU`（`EXP / RSQRT / RCP`）、`ELEMENTWISE_DIV` 与编译器拼接 `SILU`
- **`RCP`（倒数）**：采用与 `RSQRT` 同风格的「64 项 ROM 分段线性 LUT + 1 次牛顿迭代」；`±0` 得 `±inf`，`±inf` 得 `±0`，NaN 传播。
- **`--sfu=lut` 在 `fp16` vs `fp32` 模式下的精度口径**（避免在 fp32 模式下误用 fp32 的 1 ulp 断言）：
  - **`fp16` 模式**：相对 fp64 真值舍入到 fp16 的正规域误差满足 **≤ 1 个 fp16 ulp**（实测 `EXP ≤ 1 ulp`、`RSQRT = 0 ulp`、`RCP ≤ 1 ulp`）；
  - **`fp32` 模式**：64 项分段线性 LUT 的插值相对误差底噪固定在硬件查表精度上，不按 fp32 ulp 考核，改按正规域相对误差验收：
    - `EXP`（纯 64 项线性插值）：相对误差 **`≤ 2^-15`**（≈ `3.1e-5`，实测约 `1.5e-5`，远严于 fp16 的 1 ulp `2^-10`）；
    - `RSQRT / RCP`（64 项线性插值 + 1 次牛顿）：相对误差 **`≤ 2^-20`**（≈ `9.5e-7`，实测约 `1.2e-7`）；
  - 特殊值（`±0 / ±inf / NaN`）在两种模式下均须与 IEEE 754 逐项一致。
- **`ELEMENTWISE_DIV`**：硬件复用 `SFU RCP` 算出 `1 / rhs` 后再与 `lhs` 做 fp32 乘法，写回按 `dtype` 舍入；CModel 默认精确参考，`--sfu=lut` 开关开启与 RTL 一致的 LUT 近似路径。
- **`SILU` 移除硬件指令**：`SILU(x) = x / (1 + exp(-x))` 由编译器用 `VU` 原语（`MUL(imm=-1.0)` → `EXP` → `ADD(imm=1.0)` → `DIV`）在 `UB` 内拼接，不单独设硬件精度表，端到端仍需满足既有 `accuracy_check` 容差（阶段 4 可切换至 `UB` fp32 混合精度进一步压低误差）。
