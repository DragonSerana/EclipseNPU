# Qwen2.5-0.5B 全模型周期与对拍报告（阶段 1，v0.2 串行口径）

- 配置：`prefill=128`（chunk `16`，8 块），`decode=16`，`max_seq=256`
- 权重：`weights.bin` 942.66 MiB（`tie_word_embeddings=true`，无 `Wqs/Wks`，`Q1/Q2` 拆两半 RoPE + QKV bias）
- Prefill 总周期：**`394,352,134`**（实测 simulator: `394,362,438`）
- Decode 单步周期：**`56,807,446`**（16 步均值: `56,882,262`）

## PyTorch 对拍精度（原始 HF BF16 → FP32 参考）

| 用例 | Logits Cosine | Max Rel Err | Top-5 Overlap | Teacher-forced Top-1 命中 | 生成样例 |
| --- | ---: | ---: | ---: | ---: | --- |
| `prefill=8 + decode=4` | `0.99985 ~ 1.0000` | `3.31e-3 ~ 1.10e-2` | `5 / 5` | **`5 / 5`** | `. I have a problem` |
| `prefill=128 + decode=16` | `0.99993 ~ 1.0000` | `2.59e-3 ~ 7.98e-3` | `5 / 5` | **`17 / 17`** | `Hello world, this is a testiztd. A answer a made of theHello` |

*(注：`prefill=128` 使用固定 16-token 重复 prompt，NPU 与 PyTorch 逐 token 完全一致。)*

## 分算子周期拆解

| 指令 | Prefill 条数 | Prefill 周期 | 占比 | Decode 单步条数 | Decode 单步周期 | 占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DMA_LOAD` | 120741 | 203,046,890 | 51.5% | 16454 | 32,757,842 | 57.7% |
| `MATMUL` | 41104 | 184,950,080 | 46.9% | 5824 | 23,261,504 | 40.9% |
| `DMA_STORE` | 22033 | 4,006,498 | 1.0% | 2754 | 493,930 | 0.9% |
| `REDUCE` | 5762 | 862,555 | 0.2% | 722 | 109,915 | 0.2% |
| `ACT` | 3265 | 837,513 | 0.2% | 409 | 104,697 | 0.2% |
| `ELEMENTWISE_MUL` | 13635 | 294,933 | 0.1% | 1707 | 36,309 | 0.1% |
| `ELEMENTWISE_ADD` | 9985 | 169,345 | 0.0% | 1249 | 20,353 | 0.0% |
| `ELEMENTWISE_SUB` | 5760 | 98,304 | 0.0% | 720 | 12,144 | 0.0% |
| `ELEMENTWISE_DIV` | 2688 | 86,016 | 0.0% | 336 | 10,752 | 0.0% |
