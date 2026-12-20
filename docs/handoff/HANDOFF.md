# 交接：EclipseNPU 当前状态（2026-12，临时文件，读完可删）

> 给新开的对话用。**本文件自包含**，不需要读之前的对话记录。
> 权威文档：`docs/plans/roadmap.md`（v0.9）/ `h3-plan.md` / `rtl-plan.md` / `spec/isa.md`。

## 0. 项目一句话

自研 NPU：ISA + MLIR 编译器 + cmodel/simulator，目标是跑通 **Qwen2.5-0.5B**。
用户是 EE 背景，**主攻「编译器 / 算子」岗位**，RTL 是学习支线（已挂起）。

## 1. 对话与工作约定（照着做，别试探）

- **中文**，回答**短、直接**，不要长篇大论堆信息。
- **代码里少写注释**——用户自己加注释。
- **不要擅自大改已有文件**；大范围改动先问一句。
- 用户是 RTL / MLIR **初学者**：概念要讲透（类比、举例、画图），但别一次灌太多，**一次只推一小步**。
- 用户反复强调过的原话：「你和我说目标是什么，然后我实现，你在看问题」。
- 结论要**回填文档**（spec / plan / notes），这是本项目的一等制度。

## 2. 验证过的基线（2026-12-10 实跑，全绿）

| 命令 | 结果 |
| --- | --- |
| `ninja -C build check-eclipse` | **29/29 PASS**（lit） |
| `ninja -C build check-golden` | `total = 11536`，no hazards；外加 argmax golden（值逐位、索引零错）与 attention golden（cos 0.999996，**PASS**） |
| `ninja -C build check-accuracy` | **ALL PASS**（34 个 e2e 用例，含 argmax / attention / 多头 GQA / down_proj 全形状 / silu） |
| `ninja -C build check-layer-attn` | **LAYER ATTN: ALL PASS**（H3.5 单层 attention 块：prefill + decode 2 步，KV 行逐位一致） |
| `ninja -C build check-layer-mlp` | **LAYER MLP: ALL PASS**（SwiGLU MLP 块，prefill/decode，cycle 1658907） |
| `ninja -C build check-layer` | **LAYER: ALL PASS**（H3.5 整层：attention 块 + MLP 块两个 kernel 顺序，prefill + decode 2 步） |
| `ninja -C build cycle-report` | 分引擎时间账（31 case）；报告在 `docs/notes/cycle-report-h3.md` |

**改动文档后先跑这三条**，别把基线弄脏。`11536` 是 H1 的历史基线，**必须永远可复现**。

## 3. 主线位置

- **H1 ✅**：ISA v0.1 + cmodel + cycle 模型
- **H2 ✅**：linalg → Eclipse 编译链 + lit + e2e + CI
- **H3 ✅ 收口（2026-12）**：H3.1 审计、H3.2 ISA v0.2、H3.3 三算子（matmul / reduce+argmax / attention 单头+多头）、H3.4 收尾（cycle 报告 / ops-audit 定稿 / CI / H3.5 移交注记）全部完成。
- **H3.5 进行中（2026-12）**：**单层 attention 块 ✅**（`tests/e2e/layer_attn_*.mlir` / `tools/layer_attn_check.py`）；**SwiGLU MLP 块 ✅**（`tests/e2e/layer_mlp.mlir` / `tools/layer_mlp_check.py`）；**整层（两 kernel 顺序）✅**（`tools/layer_check.py`，prefill + decode 2 步）。**未做**：单 kernel 融合、权重转换工具、分算子 cycle 拆解、DDR 静态布局规划器。下一站：

| 算子 | 状态 |
| --- | --- |
| matmul | ✅ K+N 分块（tile 尺寸按 SRAM 预算推）+ DMA transB + tile 尺寸自适应。**还欠**：M 分块（decode）、lhs 跨 N-tile 驻留（要整个 C 驻 SRAM）、K 不整除的精确诊断 |
| reduce（max / sum / square_sum） | ✅ |
| argmax | ✅ 双输出（值 + i32 索引）、linalg 认 cmp/select 形状、golden + 编译器两版对拍 |
| attention | ✅ 单头 + causal mask：linalg 8-op 链（`QK^T` 用 transB，未物理转置）、golden + 编译器两版对拍 torch；编译器版 85.6% 于 golden（未到 90%，差值拆解见 `accuracy.md`） |
| 多头/GQA | ✅ 3D 链（reduce/ewise/act 逐 head）+ `d0 floordiv g` 的 KV 广播 + 2 头/1 KV e2e（cos 0.999997）；顺带把 SRAM 分配器从 bump 改成带生命周期保护的 free-list |

## 4. 下一步任务：matmul 的两笔硬账 → H3.5

H3.3 的三个算子（matmul / reduce+argmax / attention）全部打通，多头/GQA 也在 2026-12 收尾。
接下来的顺序：

1. ~~matmul 的两笔硬账~~（2026-12 已完成：DDR 布局按大小前进、N 分块 + tile 预算；
   down_proj 全形状 e2e 通过，多头 e2e 升到 14/2）。
2. ~~`ACT kind = SILU` 的编译器识别~~（2026-12 完成：两种 generic 写法都认，e2e 0 ulp）——
   ISA v0.2 的 op 清单至此全部兑现。
3. **H3.5 单 decoder layer 端到端**：attention 块 ✅、MLP 块 ✅、整层两 kernel ✅（2026-12）；
   剩单 kernel 融合、权重转换工具、分算子 cycle 拆解、DDR 静态布局规划器。
   风险清单见 `docs/notes/design/h3.5-handoff.md`；分引擎的时间账见 `docs/notes/cycle-report-h3.md`
   （`ninja -C build cycle-report`）。

### attention 的落地结果（✅ 已完成，2026-12）

单头 `seq=128/d=64/scale 折进 Q` 全链路打通，四个坑都踩过了，留给下一步的注记：
- **`QKᵀ` 不需要物理转置**：linalg 侧写成 generic matmul（maps `(d0,d1,d2)->(d0,d1)/(d2,d1)/(d0,d2)`），
  lowering 认成 `MATMUL{transB=1}`。`linalg.matmul_transpose_b` 在这版 MLIR 里不存在。
- **每条 DMA_STORE 后必须补 SYNC**：DMA 是异步的，链上"store 完立刻 load"会被 hazard 检查器
  判 RAW。四个 lowering 都加了，SYNC 在模型里 0 拍。
- **`DmaEmit` 要剥 `memref.cast`**：scf.for 展开后 subview 的静态 offset 被 cast 成动态 offset，
  cast 折不掉，原来直接 `llvm_unreachable`。
- **`tileK=16` 写死**是 85.6% 的主因之一（ISA 的 MATMUL 一条能做 K≤1024）。

多头/GQA（2026-12 收尾）又踩了三个：
- **GQA 广播**：`kv_head = q_head // g` 直接写进 rhs 的 affine map（`d0 floordiv g`），
  4D generic matmul 的 lowering 里把 rhs 的 batch 用 `arith.floordivsi` 算出来，展开后即常量。
  不需要新 op，也不受 `linalg.batch_matmul` "batch 必须相等"的限制。
- **3D 的 op 要逐 head 展开**：`eclipse.reduce`/`act`/`elementwise` 都只收 2D，每个 lowering
  加一层 batch 循环、每 batch 切 2D tile（SRAM 一次也只放得下一个 head 的 `[128,128]`）。
- **SRAM 分配器原来纯 bump**：多头链直接 out of SRAM。改成 free-list + 生命周期保护——
  dealloc 之后还有 use 的（elide-copies 造成的）不回收。

### 以下是 argmax 的旧计划（✅ 已完成，留档）

### 已经有的（不用写）

| 位置 | 状态 |
| --- | --- |
| 方言 | `Eclipse_ReduceOp` 已有 `Optional<Eclipse_SRAMIndexMemRef>:$idx`；另有专门的 `Eclipse_SRAMIndexMemRef`（2D i32 在 SRAM） |
| **emit** | `compiler/lib/Dialect/Eclipse/Transforms/EclipseToEasm/ReduceEmit.cpp:23-27` **已经**读 `getIdx()` → 取 `SramOp` 地址 → 传给 `idxAddr` |
| cmodel | `runtime/lib/cmodel_exec.cpp` 的 `ReduceKind::ARGMAX` 分支 + `cmodel_cycles.cpp` 的 `ARGMAX_ELEM_PER_CYCLE` 都实现了 |

### 缺的（要写）

| # | 缺口 | 位置 |
| --- | --- | --- |
| 1 | `matchReduceBody` 只认 `SUM` / `SQUARE_SUM` / `MAX`，**不认 argmax** | `compiler/lib/Conversion/ConvertLinalgToEclipse/ReduceLowering.cpp:58-92` |
| 2 | `lowerReduce` **没有 idx 参数**，`ReduceOp::create(..., Value(), ...)` 硬编码空 | 同文件 `:22` 和 `:43` |
| 3 | idx 没有 SRAM alloc、没有 `DmaStore` 写回 DDR | 同文件 |
| 4 | 没有 argmax 的 lit / e2e | `tests/` |

**一句话：后端（emit + cmodel）全通，只缺「前端认出来 + 把 idx 接上 SRAM」。约 100–150 行 + 测试。**

### 四步计划

1. **先打通 emit（半天，不碰前端）**：手写 lit 测试，直接在 Eclipse 方言层写
   `eclipse.reduce %src, %dst, %idx {kind = argmax} : ...`，看 `.easm` 里的 `idxAddr` 对不对。
2. **补 `lowerReduce` 的 idx 通路（1–2 天）**：加 `Value idx` 参数 → `memref::AllocOp` 出 i32 SRAM → 接进 `ReduceOp` → 加 `DmaStore` 写回 → 加 `Dealloc`。
3. **让 `matchReduceBody` 认 argmax（1–2 天，唯一有风险）**：argmax 在 linalg 里**没有标准 op**，只能靠 `linalg.generic` 的 combiner body 认（`linalg.index` + 比较 + `arith.select`）。**先做 30 分钟侦察**：写个带 `linalg.index` 和双输出（f16 值 + i32 索引）的 `linalg.generic`，跑 `--convert-linalg-to-eclipse`，看是「不认」还是「直接崩」。**退路**：在 Eclipse 层直接写 argmax——H3.3 只要求「两版对拍」，不要求必须从 linalg 下来。
4. **e2e 对拍（1–2 天）**：手写 `.easm` golden 一份 + 编译器版一份，两版都对 PyTorch。**尺寸别用 `[128, 151936]`**，先用 `[128, 512]` 或 `[64, 256]`。

**语义细节（别写错）**：`isa.md` 规定 ARGMAX **并列取第一个**、**NaN 视为最大**（返回第一个 NaN 的索引）；索引是 **u32**（因为 151936 > 65535）。

## 5. RTL 支线：已挂起，**不要重开**

- **R1 ✅**（valid/ready + skid buffer）、**R2 ✅**（bank 化 SRAM + 仲裁，2026-10）、**R3.1 ✅**（DMA 单体，2026-10）。
- **R3.2 / R3.3 挂起**，预算已清零。理由：取指拍数要回填 cycle 模型，而 cmodel 现在 `SYNC` 返回 0、指令由 host `push`、`computeCycles` 逐条累加——**取指这一项在模型里没有位置**。
- **重启触发条件**写在 `docs/plans/rtl-plan.md` §4 的 R3 里（三条，满足任一条再开）。
- R3.1 已回填的三条结论（`docs/notes/design/rtl-r3.md` §6.1）：突发数与公式误差 0；跨行无气泡（禁止跨行会慢 9%）；**`DMA_FIXED_OVERHEAD` 实测 7 拍，模型写 16 拍**。

> **⚠️ 上次卡住的教训**：R3.1 做完后，对话在 **DDR 颗粒细节**（BL8 / 双沿 / 两侧时钟比 / x16 引脚）上漂了 20 多轮。那些是教科书知识，对目标岗位边际收益≈0，而且**已被 cmodel 的常量吸收，模型里根本不存在**。**如果再出现这类话题，直接把人拉回主线。**

## 6. 绝对不要做的事

- 不要重开 RTL 支线（除非触发条件满足）。
- 不要往 DDR / 存储颗粒的物理细节里钻。
- 不要用超大尺寸跑 e2e（仿真慢，会磨掉耐心）。
- 不要擅自改 ISA 语义（v0.2 已冻结；要改先走 `isa.md`）。
- **不要为了让测试过而放宽容差**——容差写在 `docs/spec/accuracy.md`。

## 7. 速查

**常量**（`runtime/include/eclipse_isa.h`）：
`DMA_BYTES_PER_CYCLE=32`（32 字节/拍 = 16 个 fp16）、`DMA_BURST_BYTES=16`、`DMA_FIXED_OVERHEAD=16`、`MAC_PER_CYCLE=256`（16×16 阵列）、`ELEM_PER_CYCLE=128`、`SFU_ELEM_PER_CYCLE=32`、`REDUCE_TREE_STEPS=7`、`ARGMAX_ELEM_PER_CYCLE=64`。SRAM = 512KB，fp16 = 2 字节。

**模型**（Qwen2.5-0.5B）：hidden 896、intermediate 4864、vocab 151936、head_dim 64、14 个 Q 头 / 2 个 KV 头（GQA）。

**目录**：
```
compiler/      MLIR 方言 + conversion + emit
runtime/       cmodel（exec / cycles）+ ISA 头
tools/         eclipse-run.cpp（.easm 运行器）、accuracy_check.py、verify.py、hazard_check.py
tests/lit/     lit 测试（check-eclipse）
tests/e2e/     linalg → 指令流 → 对拍（check-accuracy）
tests/golden/  H1 手写基线指令流（check-golden，total=11536）
docs/spec/     isa.md、accuracy.md
docs/plans/    roadmap.md、h3-plan.md、ops-audit.md、rtl-plan.md
docs/notes/    design/（rtl-r2.md、rtl-r3.md）、knowledge/（用户自己的笔记，**不要动**）
rtl/           已挂起
```
