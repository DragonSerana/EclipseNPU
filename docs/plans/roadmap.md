# EclipseNPU Roadmap v0.9

> 目标：从零完成一颗 NPU（ISA → 工具链 → 算子 → simulator/cmodel），在自研模拟器上跑通 Qwen2.5-0.5B，并在真硬件（AMD RDNA4，9070 XT）上验证同一套编译/tiling 方法论。
> 方向取舍：主攻编译器 + 算子。通信不设为主线目标；多卡是 LLM 里程碑之后的远期可选项。
> 验收原则：每一步的数值验证一律与 PyTorch 参考对拍。里程碑只有同时满足验收标准和产出物才算 done。
> v0.3 变更：GPU 辅线并入主线节奏（不再后置）；LLM 里程碑保留但 done 标准写死；CNN 降为可选项；多卡降为远期可选项。
> v0.4 变更：H3 与 H4 之间插入 H3.5（单 decoder layer 端到端）——直接上全模型风险太大，先用一层把集成问题全部暴露一遍；CNN 维持可选项，不进主线。
> v0.5 变更：H3 的 v0.2 op 清单按算子审计大幅瘦身（逐条推导见 docs/plans/h3-plan.md）；超越函数"合同定精度、算法实验冻结"策略入册；新增模拟器演进线（v0.3 事件驱动调度 → H5 按需时钟驱动）。
> v0.6 变更：新增 RTL 支线（docs/plans/rtl-plan.md）——定位是学习 + cycle 模型校准，非流片；cmodel 角色从"硬件本身"反转为"合同/golden"，RTL 为实现；插入 H3.2 之后、H3.3 之前做 R1–R3。
> v0.7 变更：RTL 支线重排（rtl-plan 2026-09 调整）——单元顺序改为"先存储系统、后算术阵列"（R1 流水与反压 → R2 bank 化 SRAM 与仲裁 → R3 DMA 引擎与取指 → R4 MAC 阵列与顶层 → R5 其余执行单元按需 → R6 bit-exact 加法器可选）；定位改为与 H3.3 并行的固定预算支线，不设 gate；每层固定产出歧义清单。
> v0.8 变更：R2 完成，回填了两条影响主线形状的结论（详见 docs/plans/rtl-plan.md 与 docs/notes/design/rtl-r2.md §6）——① **布局由编译器决定**，不是硬件自动的（packed 行主序 + 2 的幂 bank 数 = 列访问 16 路冲突，慢 16 倍；padding/swizzle 是编译器的事）；② **存储不是"一块 512KB"，是"几块专用 buffer"**，lhs 和 rhs 在同一 bank 空间会互撞。→ isa.md 内存模型与 cycle 模型已同步，ops-audit §4.2 已补上端口/布局那一半的账。
> v0.9 变更（2026-12）：**R3.1 完成，RTL 支线预算清零、整条挂起，回主线 H3.3。** 三条结论（突发数与公式误差 0、跨行无气泡、`DMA_FIXED_OVERHEAD` 实测 7 拍 vs 模型 16 拍）已入 rtl-r3.md §6.1 与 rtl-plan §4。挂起理由不是难度，是**下一个能兑现的结论（R3.2 取指拍数）在 cmodel 里没有位置**，重启触发条件见 rtl-plan §4 R3。**主线此刻的位置：H3.3 三算子还差 argmax（无 lowering / 无 e2e）与 attention（无）。**

> v0.10 变更（2026-12）：**H3.3 argmax 完成**——linalg 的双输出 generic（`linalg.index` + `cmpf`/`select`）被认成 `REDUCE kind=argmax`，索引走独立的 i32 SRAM 缓冲并在指令后随 DMA_STORE 写回（`cols=2*count`），手写 golden（`tests/golden/argmax.easm`）与编译器版两版都对拍 numpy，值逐位一致、索引零错。主线当前位置：H3.3 三个算子全部打通（attention 单头 + causal mask 完成，两版对拍过；编译器版 85.6% 于手写 golden，未到 90% 判据，差值拆解见 accuracy.md）。H3.3 收尾的多头/GQA 也已完成（2026-12：3D 链 + `kv_head = q_head floordiv g` 广播 + 2 头/1 KV 头 e2e，cos 0.999997；SRAM 分配器从纯 bump 改成带生命周期保护的 free-list）。**同时核对清了一笔旧账**：matmul 的"三维 tiling"实际只做了 K 一维，N/M 分块、lhs 跨 N-tile 驻留、linalg 侧转置、DDR 静态布局、K 不整除 16 的诊断五条记进 `h3-plan §5`，是 H3.5 的前置。

> v0.11 变更（2026-12）：**H3.4 收尾完成**——① 新增 `tools/cycle_report.py` + `docs/notes/cycle-report-h3.md`，把 31 个 e2e case 拆成 MAC/DMA/向量三个引擎的时间账（结论：除 matmul 外全是内存受限；attention 单头的并行上限 2.04×、多头 1.68×，ewise/act 只有 1.04–1.25×）；② `ops-audit §8` 逐条给 ISA v0.2 一个"落了没有/证据在哪"的定稿表，并点出唯一"用上了但还不够"的 **SILU 编译器识别**；③ CI 定稿（Docker 镜像 tag = pin commit，`scripts/run-tests.sh` 跑三关），`ci-pin.md` 的"待定"全部补实；④ 新增 `docs/notes/design/h3.5-handoff.md`（能复用的资产、四件硬前置、七条集成风险）。**H3 到此收口**，下一步是 matmul 的两笔硬账（N 分块 + DDR 静态布局）再进 H3.5。

> v0.12 变更（2026-12）：**H3.3 留下的两笔 matmul 硬账清掉**——① DDR 布局改成按实际大小前进（>64KB 的 tensor 不再互相覆盖），多头 attention e2e 升到真 Qwen 的 **14 头 / 2 KV 头**；② matmul 的 N 分块 + tile 尺寸按 SRAM 预算推（`planMatmulTiles`），`up_proj` 全形状 4 个 N tile、`down_proj` 全形状 e2e 通过（H3.3 的 matmul 验收终于交掉）。attention 编译器版因此从 85.6% 升到 **87.3%** 于手写 golden。下一步：`ACT=SILU` 的编译器识别（SwiGLU 必需）→ H3.5。

> v0.13 变更（2026-12）：**`ACT kind = SILU` 的编译器识别补上**——`x/(1+exp(-x))` 和 `x*(1/(1+exp(-x)))` 两种 linalg generic 写法都认成 `eclipse.act{kind=silu}`（为此把 `math` 方言加进合法集）；e2e `act_silu_{16,128}` 对 fp64 参考 **0 ulp**。SwiGLU 现在能直接编译（`ACT{SILU}` + `EWISE_MUL`）。**ISA v0.2 的 op 清单至此全部兑现**，H3.5 的前置只剩 H3.5 自己。

> v0.14 变更（2026-12）：**H3.5 单层 attention 块打通**——RMSNorm → QKV 投影 → RoPE → GQA attention（causal）→ 输出投影 → 残差，prefill 8 token（pad 到 16）+ decode 2 步（KV cache 行写回），对拍 fp16 逐算子参考与 fp32 真值都在 `cos ≥ 0.999 / err < 1e-2` 内（实测 ~1e-3），KV 行逐位一致、旧行不被改，四关（`check-eclipse` 29/29 / `check-golden` / `check-accuracy` / 新增的 `check-layer-attn`）全绿。新增的编译器能力：**lhs 广播的 batched matmul**（head-major 投影）、**跨 batch 求和的 matmul**（o_proj `Σ_h O_h·Wo_h`）、**DDR 视图链支持任意 cast/msubview 嵌套**（写进 KV cache 切片的 `subview`、decode 从 `x_norm` 第 0 行切 K/V）。剩余：SwiGLU MLP 块 + 整层拼装 + 权重转换工具 + 层内 cycle 拆解。

> v0.15 变更（2026-12）：**H3.5 单层 MLP 块 + 整层两 kernel 跑通**——SwiGLU MLP（RMSNorm → gate/up 投影 → `ACT{SILU}` → 逐元素乘 → down 投影 → 残差，hidden 896 / intermediate 4864）对拍通过（prefill cos 0.999993 / err 1.51e-3，decode 0.999999 / 1.01e-3，cycle 1658907）；attention 块 + MLP 块用两个 kernel 顺序拼成整层，prefill + decode 2 步整层输出 cos ≥ 0.999998 / err ≤ 1.48e-3，KV 行逐位一致。顺带修了两个 SRAM 分配器的坑：**elide-copies 后 dealloc 要挪到最后一次使用之后**（否则大 tile 永远不回收）、**空闲区间要合并**（碎片会让大 tile 分配失败）。剩余：单 kernel 融合、权重转换工具、分算子 cycle 拆解、DDR 静态布局规划器。

## 指导原则

核心技能锚点：MLIR lowering 栈（linalg / transform / memref / scf）、tiling 与调度、roofline 分析、ISA 协同设计、HIP/CK 算子调优。

任何一块工作，必须落在以下三处之一：

1. 一层 IR 变换 + lit 测试
2. 一个可测量的数字——性能计数器或 roofline 位置（simulator 或真卡，占峰值的百分比）
3. 一份合同更新——ISA spec（docs/spec/isa.md）或算子审计（docs/plans/ops-audit.md）

落不进任何一处的，砍掉。

手写 kernel 是 golden 参考（规格书），不是交付物；交付物是能生成等价实现的编译器。GPU 线上的手写 HIP kernel 对未来的 MLIR 后端起同样的作用。

节奏：无外部 deadline，用里程碑和产出物代替时间表。主线 : GPU 辅线 ≈ 80 : 20，辅线的 20% 是每周固定时间，不允许被主线占用。

## H1 — ISA v0.1 完整可对拍

- cmodel 实现全部六条指令（DMA_LOAD / DMA_STORE / MATMUL / ELEMENTWISE_ADD / ACT / SYNC）
- MATMUL 按正确 fp16 语义实现：half → fp32 块内累加 → half 写回（禁止对原始字节做整数运算）；accumulate 两种模式都支持（0 = 覆盖，1 = 累加）
- 跨 K-block 的 fp16 累加误差文档化（已知限制，v0.2 由 fp32 ACC 区解决）
- simulator 实现 `computeCycles()`（MAC 吞吐 + DMA 带宽模型）；cycle 模型是一等交付物，不是附属品
- 手写指令流跑通 128×128 matmul（K 维分块 + accumulate），与 PyTorch 对拍（fp16 相对误差 < 1e-2）
- Done：对拍通过；cycle 计数可输出；误差模型文档齐备
- 产出物：matmul 对拍脚本 + 第一份 cycle 报告

## H2 — 工具链主链路 + GPU 辅线（并行）

主线：

- 定义 6 个 Eclipse leaf op（与指令一一对应）
- lowering 链从 linalg 起步，StableHLO 后置：linalg.matmul (on tensors) → tile/fuse → bufferize → convert-to-scf → convert-linalg-to-eclipse → emit ISA
- 先打通一条路径（linalg.matmul → Eclipse → 指令流），正确性优先；StableHLO 留作可选练习
- lit 测试接入主构建（打开 add_subdirectory(tests)）；仓库公开 + CI（build + lit）
- Done：编译器产出的指令流与 H1 手写指令流语义等价（同一 matmul 通过 PyTorch 对拍）；CI 绿
- 产出物：完整 lowering 链 + lit 测试 + 架构说明
- 说明：H2 的 DDR 地址先用固定 ABI（arg0/1/2 写死）；静态 DDR 布局/分配器推迟到 H3.5/H4，避免现在过度设计

辅线（9070 XT，每周 10–20%）：

- 第一步只做环境验证：ROCm 对 gfx1201 的支持、`rocminfo`、最小 HIP kernel 跑通。避开已知坑：Triton gfx12 pipelining 需 `num_stages=1`；PyTorch CK SDPA 对 gfx1201 的修复较新
- 手写 fp16 GEMM：tiling + 共享内存 + WMMA（RDNA 矩阵核；与 CDNA MFMA 不同）
- Done：GEMM 与 PyTorch 对拍通过；相对峰值吞吐的 roofline 报告
- 产出物：HIP kernel（未来 MLIR 后端的 golden 参考）+ 真卡 roofline 报告

cycle 模型与 roofline（H2 与 H4 之间随进度推进）：

- profiling：DMA 带宽利用率、MAC 利用率
- 双缓冲实验用 transform dialect 表达（不写死 C++ pass）
- 量化 padding 浪费 → v0.2 硬件 padding 决策的输入
- Done：matmul 在 simulator 上的 roofline；瓶颈定性为带宽受限或算力受限

## H3 — 算子审计 → ISA v0.2 → 三算子

- 算子审计：先选模型，再定 v0.2 的 op 列表
  - 模型：Qwen2.5-0.5B（RMSNorm + SwiGLU + GQA + RoPE；备选 TinyLlama 1.1B）
  - 产出 docs/plans/ops-audit.md：模型算子 → ISA op → 缺口 → 决策
  - 必须覆盖：嵌入层（token 依赖地址）、KV cache、RoPE、RMSNorm、SwiGLU、softmax
- 冻结 ISA v0.2：按审计结论大幅瘦身（逐条推导见 docs/plans/h3-plan.md §1，进度跟踪见 §6）：
  - EWISE_SUB/MUL/DIV（softmax 归一化、SwiGLU、RoPE）；ACT kind 扩宽 {EXP, RSQRT, SILU}——超越函数合同只定精度类（参考真值 = fp64 舍入到 fp16，normal 域 ≤2^-10 rel，subnormal/溢出行为写死），实现算法由 LUT 实验数据冻结（策略见 h3-plan §7）
  - REDUCE{kind}（softmax 的 max/sum、RMSNorm 平方和、argmax；归约方向由 cols 决定，无 axis 字段，详见 isa.md §7）、EWISE broadcast（softmax 广播减/乘）、MATMUL 加 transA/transB（KV cache / RoPE 布局）
  - DDR 扩到 2GB；DMA_LOAD_ASYNC + WAIT tag 只冻结编码，编译器支持留 v0.3
  - 审计裁决延后到 v0.3：GATHER（嵌入用逐行 DMA 够用）、fp32 ACC 区 + MOVER（已由 down_proj K 分块精度实验背书：err=6.9e-4 < 1e-2）、sin/cos 硬件单元（RoPE 用宿主预计算表，不需要）、间接寻址
  - 记录 per-input 静态编译限制：token 依赖地址（嵌入行、KV cache）在编译期烘焙进 DMA descriptor；int8 量化后置不变
- Matmul / argmax / attention 三算子
  - 每个算子两版：手写 golden + 编译器生成，两版互相及与 PyTorch 对拍
  - attention：seq≤128 时 scores（32KB）整块驻留 SRAM，两遍 softmax 即可，不需要 flash 式分块；scale=0.125 在 fp16 里精确，直接折叠进 Q 权重（详见 h3-plan §1）
  - Done：三算子对拍通过；编译器生成版性能 ≥ 手写 golden 的 90%；ISA v0.2 合同 + ops-audit 齐备
  - 产出物：ops-audit.md + ISA v0.2 + "v0.1→v0.2 每条变更由哪个模型算子驱动"的总结

## H3.5 — 单 decoder layer 端到端（H4 的探针）

- 一层 transformer 全链路对拍
  - 范围：RMSNorm → QKV projection → attention（GQA + RoPE + KV cache 写入）→ 残差 → RMSNorm → SwiGLU MLP → 残差；prefill 8 + decode 2 token
  - 目的：在小规模上把 H4 的集成问题全部暴露一遍——权重转换（safetensors → 自家格式）、多算子调度与 SRAM 编排、softmax 数值稳定性、token 依赖地址烘焙、分算子 cycle 拆解
  - H4 的通过判据：扩到全部层数后只剩"堆量"问题，不再出现新类型的问题
  - 静态 DDR 布局：为权重、activation、KV cache、embedding 等多 tensor 分配 DDR 地址，不再依赖 H2 的固定三参数 ABI
  - Done：与 PyTorch fp16 单层参考对拍通过（容差在开始时写入文档，H4 沿用）；输出分算子 cycle 拆解报告
  - 产出物：单层对拍脚本 + 权重转换工具链 + 分算子 cycle 拆解报告

## H4 — LLM 端到端

- 验收标准在开始时写死：
  - 模型 Qwen2.5-0.5B；prefill 128 + decode 16 token
  - logits/输出与 PyTorch fp16 参考对拍，容差在里程碑开始时写入文档
  - 全模型 cycle 报告
- 权重转换：safetensors → 自家格式
- 成本预核算：每 token ≈ 2×参数量 FLOP（0.5B 模型约 1 GFLOP/token）；标量仿真每 token 几十秒，prefill 128 + decode 16 一夜可出；目标是正确，不是吞吐
- 产出物：端到端集成证据（编译器输出 → ISA → 模型权重 → 正确输出）

## H5 — GPU 深潜：双后端闭环

- CK/rocBLAS 调优：双缓冲、swizzle、bank conflict、WMMA 极限、async copy
- MLIR ROCDL CodeGen 路径：H2 的 linalg 栈直接生成 HIP kernel，与 H2 手写 golden 对拍
- Done：MLIR 生成的 GEMM 在 9070 XT 上达到手写 golden 的 90%+；双后端（simulator vs. RDNA4）roofline 对比报告
- 产出物：双后端对比报告——核心面试叙事

## 模拟器演进（v0.3 触发 → H5 深化）

现状是指令记账式（total = Σ computeCycles，串行）。它撑到 H4 没问题，但 v0.2 冻结的 DMA_LOAD_ASYNC 一旦实装，并发 overlap 无法用逐条累加表达，模拟器需要升级。路线分两步，现有结构只加层不重写：

- **第一步（v0.3，事件驱动 + 资源时间线）**：指令发射时向资源模型申报占用区间（MAC 阵列 / DMA 通道 / bank 端口），SYNC 是汇合点，按依赖尽早发射，总时间 = 资源时间线的 makespan。per-instruction 成本公式全部复用为资源占用内核；bank 仲裁在这一层出现。**旧记账保留为 serial 模式**（H1 基线 11536 永可复现），新模式为 pipelined 模式——两者对同一指令流的差值本身就是 overlap 收益报告。
- **第二步（H5，按需）**：per-cycle bank 仲裁——只有当需要回答"8 bank 还是 16 bank"这类微架构问题时才建（对标公司级行为模型）。
- 防大动纪律：exec() 数据通路里不许出现任何时序概念；.easm 接口不变；超越函数 LUT 化不改指令流（合同层承诺吞吐与精度，实现随便换）。EXP 查表是否驻留 SRAM（查表读参与 bank 争用）是 v0.3 的显式合同决策，见 h3-plan §8。

## RTL 支线（v0.6 新增，2026-09 重排，详见 docs/plans/rtl-plan.md）

- 定位：学习支线（流水线/握手/反压/存储系统的设计侧理解）+ cycle 模型校准手段，**不是流片**；只写核心单元，外围用行为级模型。
- 关系反转：cmodel 从"硬件本身"升级为合同/golden，RTL 是实现；Verilator 挂进同一 harness，同一指令流双跑，在指令边界比对 SRAM/DDR + cycle（NVDLA cmod/RTL 双轨实践）。
- 节奏：R1 valid/ready 流水与反压 → R2 bank 化 SRAM 与仲裁 → R3 DMA 引擎 + descriptor 取指 → R4 16×16 MAC 阵列 + 顶层跑通 H1 指令流 → R5 LUT/EWISE/REDUCE 按需 → R6 bit-exact 加法器可选。每层独立 done，独立可停。
- 排序依据是"惩罚发生在哪"：存储系统（bank/端口/仲裁）才是惩罚的发生地，算术阵列排在它后面；done 标准是"cycle 能手算 + 波形与手算一致"，不是"与 cmodel 逐 bit 一致"。
- 插入点：与 H3.3 并行，固定每周 ≤15%，不设 gate，不阻塞主线（原"H3.3 之前先校准"的理由不成立：H3.3 的 90% 是同一模型下的相对赛跑，fill/drain 在比值里抵消）。
- **v0.9 变更（2026-12）：预算清零，整条支线挂起，回主线 H3.3。** 触发条件是"某个 cycle 常数需要校准"，而 R3.1 之后下一个能兑现的结论（R3.2 取指拍数）**在 cmodel 里没有位置**（`SYNC=0`、指令由 host `push`、`computeCycles` 逐条累加），做它等于测一个没处放的数。**重启触发**：见 rtl-plan §4 R3 的三条。**判断依据**：支线收益已兑现（见下面"进度"），继续投入会漂移到"往物理层钻"——BL8/双沿/两侧时钟比这类颗粒级细节是教科书知识，对目标岗位边际收益≈0，且已被 cmodel 的常量吸收。
- 每层固定产出歧义清单（ISA/cmodel 没定义、被 RTL 逼出来的问题），回流到 isa.md 与 cmodel。
- 与模拟器演进线的分工：模拟器演进管"系统级时序建模"（overlap/资源时间线），RTL 支线管"单元级参数校准 + 设计认知"，两者不互相替代。
- **进度**：R1 ✅（valid/ready + skid buffer）；**R2 ✅（bank 化 SRAM + 仲裁，2026-10）**；**R3.1 ✅（DMA 单体，2026-10）**；R3.2/R3.3 挂起。
  - done 标准达成：手算 17 拍 = RTL 17 拍（A 的跨步行距 128 与 bank 数 32 同源 → 16 路冲突）。
  - 三种映射对照实测：行主序 17 拍 / padding 2 拍 / XOR 3 拍。
  - **三条要记住的结论**（详见 docs/notes/design/rtl-r2.md §6.4）：
    1. **布局是杠杆，而且必须由编译器决定** —— 硬件只看地址、分不出行和列；编译器知道语义，所以 padding/swizzle 是它的活，不是硬件的自由。
    2. **先 padding 保底，等 R4 定了 tile 形状再上 swizzle** —— padding 不用设计但对任何 K 有效；swizzle 不浪费容量但必须为访问模式设计。布局策略要做成编译器里可替换的一档。
    3. **存储不是"一块 512KB"，是"几块专用 buffer"** —— lhs 跨步、rhs 连续，同一 bank 空间必互撞，只能分 buffer（昇腾 L0A/L0B/L0C 的形状）。
  - **R3.1 的三条结论**（详见 docs/notes/design/rtl-r3.md §6.1）：
    1. 突发数与 cmodel 的 `ceil` 公式**误差 0**（四个案例：256 / 256 / 60 / 132）。
    2. 搬运拍数 = `ceil(总bursts/2)`，**误差 0**；前提是**一拍内允许跨行**——禁止跨行会在不对齐案例上慢 9%（72 vs 66 拍）。
    3. **`DMA_FIXED_OVERHEAD = 16` 高估 9 拍**：RTL 实测固定开销 = `3 + DDR_LATENCY`（延迟 4 → **7 拍**），**与描述符形状无关**。→ H3.4 的 cycle 报告要标注这个差值。
  - 遗留：仲裁是固定优先级，没做轮转；swizzle 的设计留到 R4；`bank_xbar` 与 `dma` 的真实接线（现在 TB 在 C++ 里捕写口重建镜像）留到 R4 顶层。

## 可选项（主线之外）

- CNN（toy CNN → resnet50）：可选项。与日常工作的边缘视觉推理相关，但与目标岗位相关性低；LLM 主线跑通后按兴趣选做。
- 多卡（原 Phase 5）：远期可选项，H1–H4 完成后、与 H5 并行尝试——N 个 simulator 实例 + REMOTE_LOAD/REMOTE_STORE + 信箱/中断，两卡跑分片 MLP 与单卡对拍。定位是补全体系认知，不算主线交付物。注意：AMD 侧无 NCCL（对应 RCCL），真硬件通信经验需另找途径。

## 与目标岗位的对照

| 里程碑 | 覆盖的岗位要求 | 产出物 |
| ------ | -------------- | ------ |
| H1 | 细节严谨 / ISA co-design | fp16 语义修正 + 误差模型 + cycle 报告 |
| H2 主线 | 编译器（MLIR） | lowering 链 + lit + CI |
| H2 辅线 | 算子（HIP、roofline） | 手写 GEMM + 真卡 roofline |
| H3 | co-design | ops-audit + ISA v0.2 |
| H3.5 | 集成预演 | 单层对拍 + 分算子 cycle 拆解 |
| H4 | 全栈集成 | LLM 对拍 + cycle 报告 |
| H5 | 硬件的物理极限 | 双后端对比报告 |
| RTL 支线 | 从顶到底的硬件理解（差异化优势） | cmodel↔RTL 逐指令对照 + 校准后的时序参数表（bit-exact 加法器为可选单元 R6） |
