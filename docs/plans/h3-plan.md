# H3 计划

> 依据：docs/roadmap.md 的 H3 段 + H2 实际完成情况（2026-09 复核）。
> H3 一句话：审计 Qwen2.5-0.5B 需要哪些算子 → 定 ISA v0.2 → 把 matmul/argmax/attention 三个算子做成"手写 golden + 编译器生成"两版并对拍。
> 模型参数：hidden 896 / 24 层 / 14 头（GQA 2 KV 头）/ head_dim 64 / intermediate 4864 / vocab 151936。

## 1. 关键结论（决定 H3 工作量的几个推演）

逐算子过了一遍 Qwen2.5-0.5B 的结构，roadmap 里 v0.2 的占位清单比实际需要的大，能砍掉一半：

| 模型算子 | 结论 | 对 ISA v0.2 的意思 |
| --- | --- | --- |
| 嵌入查表 | 地址静态烘焙后就是逐行 DMA_LOAD（128 行 × ~44 cycle ≈ 5.6k cycle，正确性优先够用） | 不需要新 op，GATHER 延到 v0.3 |
| RoPE | cos/sin 表宿主预计算放 DDR；rotate_half 拆成前后两半连续块，4×EWISE_MUL + 2×EWISE_SUB/ADD | 不需要 GATHER，推 v0.3 |
| down_proj（K=4864） | 超过 MATMUL 的 K≤1024 上限，必须 K 分块，跨块 fp16 累加精度问题第一次真的出现 | 先做实验：K-tile=1024 分 5 块对拍 torch，过了就把 fp32 ACC+MOVER 延到 v0.3 |
| QKV/O/gate/up（N=1152~4864） | 权重矩阵 2~8.5MB 远超 512KB SRAM，必须 N 分块（N-tile=64 时 352KB，放得下） | ISA 不用改，但编译器要从只切 K 升级成 M/N/K 三维都能切，这是 H3 编译器最大的活 |
| lm_head（N=151936） | N 分块；v0.2 不做流式合并，logits 落 DDR 再逐行整块 REDUCE（实测只差 0.44%，见 §3） | 决定 REDUCE_ARGMAX 的设计；不为此加描述符字段 |
| Attention（seq≤128） | scores 128×128×2=32KB 整个放得进 SRAM，两遍 softmax 就行，不需要 flash 式分块；scale=0.125 在 fp16 里精确，直接折叠进 Q 权重 | "EclipseAttention" 从独立工程降级成一组组合 pattern |
| Softmax | 需要 rowwise 求最大/求和，还有广播减法乘法 | REDUCE 沿 cols 归约、输出 [rows,1]（无 axis 字段：rows=1 即全量），EWISE 要加 broadcast 说明 |
| RMSNorm | 求平方和、平均、rsqrt、乘 | ACT 加 RSQRT kind |
| SwiGLU silu | 拆开要 5 条指令，给 ACT 加 SILU kind 就 1 条 | ACT kind 扩宽 {EXP, RSQRT, SILU} |

所以 ISA v0.2 的最小增量：**新增 op 是 ELEMENTWISE_SUB/MUL/DIV 与 REDUCE{kind}**，外加合同修订（ACT kind 扩宽、EWISE 的 broadcast、MATMUL 的 transA/transB）、DDR 扩到 2GB、DMA_LOAD_ASYNC/WAIT 只冻结编码不写编译器支持。每条变更都要写清楚是哪个模型算子逼出来的。

## 2. 阶段拆分

### H3.1 算子审计 + 冻结 ISA v0.2（1.5–2 周）

1. 写 docs/plans/ops-audit.md：模型参数表 → 逐层算子分解（prefill 128 和 decode 各过一遍）→ 每个算子对应哪些 ISA op → 缺什么 → 怎么决策。第 1 节的表就是骨架；
2. 三个小实验，记录数据：
   - down_proj 按 K=1024 切 5 块的精度——**已完成**：err=6.9e-4 < 1e-2，PASS → fp32 ACC + MOVER 推 v0.3；
   - GATHER 和逐行 DMA 的 cycle 对比——**已完成**：逐行 DMA ≈9216 cycle、占比小 → GATHER 推 v0.3；
   - EXP/RSQRT 的 LUT 项数 vs 误差——**已完成**：数据见 docs/spec/accuracy.md（N≥32 时 LUT 误差已低于 fp16 舍入）；
   - REDUCE 的编码与数值合同——**已完成**（2026-09 讨论定稿）：无 axis 字段、四个 kind、
     ARGMAX 双输出 + u32 索引、固定二叉归约 + 指令内 fp32 累加器。见 docs/spec/isa.md §7
     与 docs/spec/accuracy.md；
3. 冻结 ISA v0.2：新 op 的 ODS + spec 更新（v0.1 的六条指令语义不变；新增 opcode 按族分组插入，编号会动，但 `.easm` 是文本、按名字解析，不受影响）+ "v0.1→v0.2 每条变更由哪个算子驱动"对照表 + 已知限制（token 地址静态烘焙、16×16 阵列在 M=1 时浪费 15/16、列规约无独立模式、int8 后置）。

做完的标志：每个模型算子都有映射或者写明为什么延后；v0.2 合同冻结，不再回头改。

### H3.2 cmodel/simulator 升到 v0.2（1–1.5 周）

1. 新 op 的 cmodel 实现 + computeCycles + verifier + EclipseConstants 同步；DDR 扩 2GB；
   - 超越函数（EXP/RSQRT/SILU）的 cmodel 先调 libm 占位，精度合同见第 7 节；computeCycles 用吞吐参数建模，与内部算法无关；
2. 做掉一直搁置的 MATMUL 固定开销，但形式是 **per 输出 tile**，不是 per-instruction 常数：H3 要对比"编译器生成版和手写版的 cycle"，而现在的 `ceil(M*N/MAC_PER_CYCLE)*K` 里没有任何一项随输出 tile 数增长，小 K 块看起来就是免费的（H2 的 K=16 分块把 128×128×128 切成 8 条 MATMUL，每条 64 个 tile，per-instruction 常数只加 `8D` 拍，per-tile 项要加 `512D` 拍）。改成 `ceil(M/16)×ceil(N/16)×(K+D)`，D 先填假设值并在注释里写明是模型假设（R4 的 RTL 负责确认 FSM 有没有额外 stall，见 rtl-plan §4）；
3. hazard_check.py 认识新 opcode（现在只认六条指令，新 op 一进来就查不了）；
4. 每个新 op：lit 正反例 + 单 op 手写指令流 + 和 torch 对拍。

做完的标志：所有新 op 单测全绿。

### H3.R（2026-09 插入，2026-09 重排）：RTL 核心单元并行推进（R1–R4，R5/R6 按需）

定位改动：从"H3.3 之前必须做完的校准步骤"改成"与 H3.3 并行、固定每周 ≤15%、不设 gate 的学习支线"。理由：H3.3 的 90% 是同一模型下的相对赛跑，fill/drain 在比值里抵消，不依赖校准值；把 RTL 当前置门只会互相拖累。cmodel 是合同/golden、RTL 是实现的关系不变，完整计划见 docs/plans/rtl-plan.md。

顺序按"惩罚发生在哪"排，不按算术难度排：

1. R1：valid/ready 流水与反压（skid buffer + 一个真实 stall 源）；
2. R2：bank 化 SRAM 与仲裁（先写端口预算：16×16 阵列每拍 32 个元素读，DMA 通道只有 16 元素/拍）；"bank 数怎么决定 N_tile"要能用端口预算重新推一遍 ops-audit §4.2；
3. R3：DMA 引擎 + descriptor 取指。取指拍数是 cmodel 里没有的一项（host 直接 push），这是模型有意串行 vs RTL 真并发的第一笔差异；
4. R4：16×16 MAC 阵列 + 顶层跑通 H1 指令流，范围含 transA/transB、accumulate、M/N/K 非 16 倍数时的尾块；回填 per-tile 形式的 `(K+D)`，并把 wave quantization 改成 `ceil(M/16)×ceil(N/16)`（对 H1 基线是 no-op，11536 不变）；
5. R5：LUT/EWISE/REDUCE 按需；R6：bit-exact 加法器可选，随时可停。

done：每层的标准是"cycle 能手算 + 波形与手算一致 + 歧义清单有新增"，不用"与 cmodel 逐 bit 一致"当通用标准（bit-exact 只由 R6 单独承担）。R4 的数值验收口径是"相对 fp64 参考 ≤1 ulp，且误差不差于 cmodel"。校准值落在 H3.4 的 cycle 报告里；R5 之前 `ACT_FIXED_OVERHEAD`、`REDUCE_TREE_STEPS`、`SFU_ELEM_PER_CYCLE` 仍是假设值，报告里要标注。

前置（不是 RTL 的工作，但没有它 RTL 没有可比对象）：先把 cycle 模型的形状改对（H3.2 第 2 项 + wave quantization），再出一张假设值敏感度表（D ∈ {0,2,4,8}、SFU 1/4 vs 1/1、`ELEM_PER_CYCLE` 128 vs 64 各自会不会翻转 H3.3 的 90% 判定）。纸面改动，半天到一天。

### H3.3 三个算子（2.5–3.5 周，H3 最重的部分）

1. MatmulLowering tiling：**目前实际只做了 K 一维**（2026-12 核对 `MatmulLowering.cpp`）——
   K 按 `tileK=16` 分块、首块 `acc=false` 其余 `acc=true` 接力、dst tile 驻留 SRAM 最后一次 store。
   计划里的另外两维都没落地：**N 不分块**（`rhs` tile 就是整 N、`dst` 整块 `[M,N]` 驻 SRAM，
   N>2048 就超 512KB，up/gate 的 N=4864 过不去）、**M 不分块**、**lhs 跨 N-tile 驻留无从谈起**
   （没有 N 循环）。`transA/transB` 只在 `eclipse.matmul`/emit/cmodel 层，conversion 只认
   `linalg::MatmulOp`。验收（down_proj 全形状跑通并对拍 torch）未做，且被 DDR ABI 挡住。
   差量清单见 §5 第 1–5 条。
2. argmax：**✅ 已完成（2026-12）**——cmodel 的 ARGMAX 分支、linalg 双输出 generic 认成
   `kind=argmax`、i32 索引走独立 SRAM + DMA_STORE，手写 golden（`tests/golden/argmax.easm`）
   与编译器版都对拍、值逐位一致索引零错，两版 cycle 相同（6192）。**未做**：lm_head 的 N 分块
   （那是 matmul 的 N tiling，见 §5 第 1 条）、logits 落 DDR 再整块 REDUCE 的完整 pattern；
3. attention：**✅ 单头 + causal mask 已完成（2026-12）**——编译器版（`tests/e2e/attention_128.mlir`）与手写 golden（`tests/golden/attention.easm`）都对拍 torch fp16：cos 0.999995 / err 4.96e-4（容差 1e-2），两版都过 hazard。cycle：golden 14296 / 编译器 16696 = **85.6%，没到 90% 判据**；差值拆解（`tileK` 写死 16、Pn 落 DDR 后被切片读）写在 `docs/spec/accuracy.md`，属调度问题，记 H3.4。下面是原定的口径：**H3.3 只做单头 + causal mask**（2026-12 定），shape 取真 Qwen 的数：`seq=128`、`head_dim=64`、`scale=0.125` 折进 Q（`1/sqrt(64)` 在 fp16 里精确）。输入 Q/K/V `[128,64]` fp16 → O `[128,64]`。指令链：
   `MATMUL(transB)` → `EWISE_ADD(mask)` → `REDUCE MAX` → `EWISE_SUB(列广播)` → `ACT EXP` → `REDUCE SUM` → `EWISE_DIV(列广播)` → `MATMUL`。
   **causal mask 必须带**：预生成 `[128,128]` fp16 掩码（上三角 −inf、其余 0）放 DDR，加在 REDUCE MAX 之前，成本一条 `EWISE_ADD`（读 32KB ≈ 1040 拍）。不带 mask 的对拍对象就不是 Qwen 的 prefill。
   两遍 softmax（先减行 max 再除和）是数值必需，不是优化：`exp` 输入超过 ~11 就 fp16 inf。
   交付：手写 golden（`tests/golden/attention.easm`）+ 编译器版，两版对拍 torch fp16；容差开工时写进 `docs/spec/accuracy.md`。
4. **多头 / GQA 的 lowering（H3.3 收尾，明确不推 H3.5）——✅ 已完成（2026-12）**：侦察结论：`linalg.batch_matmul` 现在表现为**合法化失败**（不是崩溃），所以第一步加 pattern 即可，不用先修 `DmaEmit`；真正的可能崩点在"3D 基址切 2D 视图"那一步（`DmaEmit` 的地址算术目前假设 2D packed 基址）。
   **已完成（2026-12）**：`linalg.batch_matmul` 的 lowering（batch 维外面一个 `scf.for`，每个 batch 把 3D DDR 视图切成 2D rank-reduced subview，复用原来的 K 分块），`DmaEmit` 改成按 packed stride 算线性偏移（同时支持 2D/3D 基址），`[4,32,16]×[4,16,32]` 与 numpy 逐位一致，lit `batch_matmul_lowering.mlir`。
   **全部落地**：①3D 的 reduce/ewise/act（每个 lowering 里 batch 维一个循环，每 batch 一个 head 的 2D tile）；②4 个 iterator 的 generic matmul（batch + 可选 transB + rhs 的 batch 下标可以是 `d0 floordiv g`，即 GQA 广播）；③`kv_head = q_head/g` 就用这个 floordiv 表达，不需要新 op；④多头 e2e `tests/e2e/attention_multihead_128.mlir`（2 Q 头 / 1 KV 头）：对拍 torch **cos 0.999997 / err 7.7e-4**，cycle 54832，hazard ok，lit `attention_multihead_lowering.mlir`。
   **顺带修的一个真问题**：SRAM 分配器原来是纯 bump，链式算子的中间 buffer 永不回收，多头 attention 直接报 out of SRAM。改成了**按 dealloc 回收的 free-list**，并且加了保护——elide-copies 会把消费者重定向到生产者的 SRAM buffer、留下"dealloc 之后还有 use"的值，这种不回收（否则会被后面的 alloc 复用踩数据）。这是"内存规划"这条线的第一块，真正的区间分配仍等 v0.3 的资源时间线。14 个 Q 头对 2 个 KV 头，`kv_head = q_head / 7`。补法是把 attention 链扩到 3D：`linalg.batch_matmul`（或带 batch 维的 generic matmul）+ 3D 的 reduce/ewise/act。**具体的坎**（2026-12 摸底）：①`Eclipse_SRAMMemRef` 是 2D，`eclipse.act`/`eclipse.reduce` 的 operand 都只收 2D；②`DmaEmit` 的地址算术假设 DDR 基址是 2D packed 的，batch 维要先把 3D 切出 2D 视图（rank-reduced subview）再算偏移；③GQA 的 7:1 广播在 linalg 里没有具名 op，得用带 batch 广播的 generic。工作量估计 1–2 天 + 3 个 lit。**不能推到 H3.5**：那头还有 RoPE、KV cache 写入、权重转换、层内 SRAM 编排，挤在一起出问题难归因。H3.5 只使用、不再造。
5. 每个算子：两版都过 hazard 检查器 + cycle 报告 + 编译器版 ≥ 手写版的 90%（同样调度下应该接近 100%，留 10% 是给调度差异的余量）。

做完的标志：三个算子两版对拍全过（attention 带 mask）✅、多头/GQA 的 lowering ✅；**性能线未达标**（attention 编译器版 85.6% 于手写 golden，差值拆解见 `docs/spec/accuracy.md`，是调度不是 cmodel）。

### H3.4 收尾（0.5–1 周）

多头/GQA 的 lowering 收尾（若 H3.3 末尾没做完）、cycle-report-h3（分算子的 MAC/DMA 利用率）、ops-audit 定稿、CI 绿、给 H3.5 留移交注记（token 地址烘焙、KV cache 地址管理、权重转换工具的接口这些集成风险）。

## 3. 如果卡住了，按这个顺序砍

1. GATHER 推到 v0.3，先用逐行 DMA（有数据背书）；
2. fp32 ACC + MOVER 推到 v0.3（K 分块精度实验过了就触发）；
3. attention 两遍 softmax 精度实在不行，才考虑 flash 式分块（预计用不上）；
4. argmax：**v0.2 直接走"logits 落 DDR 再逐行整块 REDUCE"**（2026-09 定，不再是"卡住才退化"）。
   实测 prefill（M=128 / K=896 / N=151936，N-tile=64，2374 块）：兜底 2.62M cycle
   vs 流式 2.28M，差 0.34M，占 lm_head 本身 76.6M 的 **0.44%**。流式合并还要给 REDUCE
   加 `accumulate` + `indexBase` 两个字段（合并是 compare+select，ISA 里没有 CMP/SELECT，
   硬件不做就只能靠间接寻址 gather 块内索引，而间接寻址已推 v0.3），不值。
   两个前提：DMA 32B/cycle 对 MAC 256/cycle 富余；一整行 logits 放得进 SRAM
   （151936×2B = 304KB < 512KB）。前提变了要重算这笔账。
   流式合并随 v0.3 的 no-load/no-store 调度器一起做——它本质是"数据不落 DDR"的副产品，
   不是独立优化。decode（seq=1）两者都不需要：一行 logits 直接进 SRAM 整块归约；
5. 三维 tiling 卡住，先保 K+N 两维（M 固定 128），M 分块挪到 H3.5。

## 4. 时间预估

6–9 周业余时间，RTL 支线按固定 ≤15% 并行推进、不计入主线工时（原"插入 2–4 周"作废，RTL 不再是前置步骤）。比 roadmap 估的 4–8 周略长，多出来的主要在三维 tiling——从"只切一个循环"到"真正的 GEMM 调度"是个台阶，但这也是 H3 里最值钱的部分。

## 5. 记到 H3.5 门口的事

1. **matmul 的 N 分块——✅ 已完成（2026-12）**：tile 由 SRAM 预算推（`planMatmulTiles`：tileK 优先放大、
   tileN 再放到最大，预算 384KB），N 外层分块 + 每块 K 累加；`up_proj` 全形状 `[128,896]×[896,4864]`
   → tileN=1344 / tileK=16 / 4 个 N tile（lit `matmul_ntile.mlir`）；`down_proj` 全形状
   `[128,4864]×[4864,896]` 作为 e2e 验收通过（cos 0.999984 / err 2.9e-3，cycle 2.50M）。
   **lhs 跨 N-tile 驻留仍未做**（要整个 C 驻 SRAM 的循环顺序）。下面是当初的记录：现在 `rhs` tile 是整 N、`dst` 是整块 `[M,N]` 驻 SRAM。N=896（down_proj）占 224KB 放得下，N=4864（up/gate）要 1.24MB，超 512KB。H3.5 之前必须加 N 循环，有了它才谈得上"lhs 跨 N-tile 驻留"（同一个 lhs tile 被 N 个 tile 共用、只 load 一次）。**tileM/tileN/tileK 要一起按 SRAM 预算定**（`M*tileN + M*tileK + tileK*tileN` ≤ 512KB，且 tileK≤1024、16 对齐），别只补 N、K 还写死 16；这个预算在**串行模型**下是保守下界，排流水后要换成"任意时刻存活 buffer 之和"（见 roadmap 的模拟器演进，v0.3 上资源时间线时替换）。
2. **DDR 静态布局——✅ 已完成（2026-12）**：`EclipseAllocate` 和 `eclipse-run` 两侧改成同一规则
   （每块按实际大小向上取整到 64KB 前进），多头 e2e 因此升到真 Qwen 的 **14 Q 头 / 2 KV 头**
   （cos 0.999997）。下面是当初的记录：`EclipseAllocate` 给每个函数参数、每块输出固定加 `0x10000`（64KB），不看实际大小；`eclipse-run` 写输入也按同样步长。超过 64KB 的 tensor 会互相覆盖——down_proj 的 B 是 8.7MB，现在根本跑不了。H2 的"固定三参数 ABI 先写死"到这里到期。
3. **M 分块**：M 固定，decode 的 M=1 也按整块发，和下面第 6 条的 wave quantization 是同一笔账。
4. **linalg 侧的转置**：`transA/transB` 只在 `eclipse.matmul`/emit/cmodel 有，conversion 只注册了 `linalg::MatmulOp`。attention 的 `QK^T` 要么在 linalg 先插 `linalg.transpose`，要么补一个认转置形式的 pattern。
5. **K 不整除 16 会崩**：`MatmulLowering` 里是 `llvm_unreachable`，不是诊断。现有 shape（896/4864/64/128）都能整除 16，所以没炸过。
6. 16×16 阵列波形量化问题：H3 的测试 shape 都很友好（M=128）不会暴露，但 decode 一进来主力算子就是 M=1 的 GEMV，会浪费 15/16 的 lane。H3.5 开工时要决定：cycle 模型改成 ceil(M/16)×ceil(N/16)（历史基线数字两边一起改）还是先只写文档。

## 6. isa添加
ELEMENTWISE_SUB / MUL / DIV	 已完成
ACT kind 扩宽 {EXP, RSQRT, SILU}	EXP/RSQRT/SILU 都已完成（e2e 逐位一致，0 ulp；SILU 的编译器识别 2026-12 补上，两种 generic 写法都认）
MATMUL 加 transA/transB
ELEMENTWISE 加 rhs 读模式	已完成（EwiseParam 加 cols/rhsBlk/rhsStride，参数纯从 shape 推）
REDUCE{kind}	设计已冻结（2026-09 定）：无 axis 字段（归约方向由 cols 决定，rows=1 即全量）；
	kind={MAX,SUM,SQUARE_SUM,ARGMAX}；ARGMAX 双输出（值 fp16 + 索引 u32，索引必须是 u32
	因为 151936 > 65535）；行内固定二叉归约 + 指令内 fp32 累加器；列规约不支持
	（无驱动算子，两条绕法见 docs/spec/isa.md 文末）。
	实现已完成（2026-12）：cmodel（ARGMAX 分支 + 64 元素/拍）与编译器（linalg 双输出
	generic 认成 kind=argmax、idx 走 i32 SRAM + DMA_STORE）都通了；手写 golden
	tests/golden/argmax.easm 与编译器版都对拍 numpy，值逐位一致、索引零错。
DDR 扩 2GB	已完成（DDR_SIZE=0x80000000，基址 0x80000000→0x40000000 避开 uint32 回绕）

## 7. 超越函数策略（EXP/RSQRT/SILU）：合同定精度，实现分三步

> 决策（2026-09 讨论定稿）：cmodel 是硬件定义本身（无 RTL 对标对象），超越函数的**实现算法**（LUT 大小、插值、舍入）不在合同里绑死，合同只定**精度类**；算法由实验数据冻结。参照 NVDLA cmod/RTL 单一数据源实践（deepwiki.com/nvdla/hw/6-c-model）。

### 原则

- ISA 合同写"结果与真值误差 ≤ 某界"，不写"用 LUT 实现"——实现算法是电路层决策，属于 accuracy.md 和 spec 附录，不属于 opcode 语义。
- **cycle 与算法无关**：EXP 这类固定功能单元时序是数据无关的，computeCycles 只需要吞吐合同（每 kind 一个 per-element 速率 + 一个固定开销，注释注明是假设值）。LUT 内容影响的是数值误差，不影响 cycle 公式。速率**按 kind 分档**：RELU 是 `max(0,x)`、真芯片满速，取 `ELEM_PER_CYCLE`；EXP/RSQRT 参照 NV SFU 的 **1/4 rate**（ex2.approx/rcp.approx 的误差预算白纸黑字写在 PTX 文档里），先验取 `ELEM_PER_CYCLE/4`。等 attention 的 cycle 报告出来后用数据修正。**注意**：新增 `ACT_FIXED_OVERHEAD` 会让现有 relu 基线（matmul_add_relu_128 = 12832）变化，和 MATMUL 加 per-tile `(K+D)` 项一样要重算 baseline。
- "玩具"的分界线不是调 libm，而是有没有合同 + 排期的替换计划；本节就是替换计划。

### 三步走

1. **占位（H3.2 默认路径）**：cmodel 调 libm——EXP 用 `expf`，RSQRT 用 `1.f/sqrtf`，SILU 用 expf 组合（x/(1+e^-x)），倒数/除法由 ELEMENTWISE_DIV 承担。ISA v0.2 合同写精度类，三件事缺一不可：
   - **参考真值钉死为 fp64 计算后舍入到 fp16**（不能用 torch 当真值——版本和后端会漂移；torch 只是对拍对象）；normal 域 rel err ≤ 2^-10；
   - **subnormal 域相对误差无定义**（次正规的 ulp 相对值巨大），按绝对误差或明确 flush 行为写死；
   - **溢出行为写死**（大正数输入：饱和到 65504 还是产生 inf）——ACT 是通用 op，不能只按 softmax 的输入域想。
2. **实验（H3.1 冻结前做，纯 numpy 不写 cmodel）**：候选算法 `e^x = 2^(x·log2e) = 2^n · 2^f`，f∈[0,1) 均匀 LUT + 线性插值，扫 N∈{32,64,128,256}。**已完成**（脚本 scripts/lut_experiment.py，输入穷举全部有限 fp16）：插值误差实测 = 0.06/N²（与先验吻合），fp16 输出 **N≥32 即满足 ≤1 ulp**；但**不是逐位相同**（N=64 时约 1.1% 输入差 1 ulp），所以合同写"≤1 ulp"。RSQRT 单独扫（LUT+1 牛顿后逐位一致；只查表 N=32 时 max ulp=2）。数据见 docs/spec/accuracy.md。
   - 做完：v0.2 直接冻结算法（表大小、索引算法、插值、舍入模式写进 spec）；
   - 没做完：v0.2 只冻结精度类，算法冻结降为附录任务，不阻塞 H3.2。
3. **冻结（算法定了之后）**：表由 scripts/ 下 Python 脚本生成 C 头文件（单一数据源，同步写 spec 附录）；cmodel 从 libm 占位切换为 LUT 实现；accuracy.md 记录切换前后的对拍容差变化。**spec 附录冻结和 cmodel 切换解耦**：附录冻结随 v0.2 走；cmodel 切换放 H3.4 收尾或独立实验分支——libm 在精度类内继续合法值班，不阻塞三算子。**切换时必须保留一条 exact（libm）路径**（编译期开关或运行模式）：否则将来对拍出问题，分不清是编译器错还是 SFU 近似。

### 同策略覆盖

- **RSQRT / DIV**：候选 rcp 近似 + 1 次 Newton 迭代，同样先扫精度再冻结（硬件除法器比 exp 还贵，真实 NPU 基本不造；v0.2 的 ELEMENTWISE_DIV 就是这条路的合同入口）。
- **RoPE 的 sin/cos**：已由第 1 节"宿主预计算表放 DDR"决策覆盖，不需要硬件单元。
- **SILU**：单 kind 内部仍走 exp 路径，精度合同按组合传播写清楚（sigmoid 的 exp 误差 → 乘 x 后的传播）。

## 8. LUT 表放哪：ROM（v0.2 默认）vs SRAM（v0.3 决策点）

- v0.2 默认 **ROM**：表固化在 ACT 单元里，不可寻址——占用就是 spec 附录里的一行设计常数（64 项 × 2B = 128B 硅面积），模拟器里没有它的地址，谈不上"模拟占用"。
- **SRAM 驻留（v0.3 决策点，可提前为 H3.4 实验分支）**：表由宿主预计算 → .raw → eclipse-run 按 ABI 写 DDR → 编译器在序言发一条 DMA_LOAD 常驻 SRAM → ACT 描述符加 `lutAddr` 字段。
  - **eclipse-allocate 不用重写**：表在 IR 里就是一个普通只读 SRAM buffer，走现有 bump/golden-mirror 流程零改动；走"保留区"方案也只改 2 行（bump 起点后移，和 mirror 重叠修复同款机制）。分配策略只在"策略变化"（动态分配、lifetime 重用）时才重写，"多一种 buffer"不触发。
  - 真正的代价在合同层：描述符加字段走冻结流程。代码全是零头（conversion 几十行、emit 几行、exec 几十行、loader 几行）。
  - 收益：查表读变成真实访存流，和数据读抢 bank——正好给 v0.3 的事件驱动调度器（见 roadmap"模拟器演进"节）当第一个真实用例。
   - 业内先例：NVDLA SDP/CDP 的激活 LUT 就是这个模式——表驻片上 RAM、软件经寄存器接口加载、硬件线性插值（X 表 65 项 + Y 表 257 项、16bit/项、越界斜率外推、hit/miss 统计计数器），出处见 rtl-plan §2.1。注意 NVDLA 的 X 表还有"指数模式"（索引走 log2 域，LRN 场景），比我们 §7 的均匀 LUT 更进一步——v0.3 若嫌 64 项精度不够可以抄这个两级方案。