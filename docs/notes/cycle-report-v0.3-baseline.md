# Qwen2.5-0.5B 单层 v0.3 Baseline 体检报告

> 生成阶段：阶段 2.7（ISA v0.3 + 纯净 `UB → MTE → L0 → Cube → L0C → Fixpipe → UB` 单通路 + 保守 `SYNC` 基础迁移）。
> 模拟器：`build/bin/eclipse-run-o3`（事件驱动架构时序模型，含 32B 取指/256B I-Buffer、4 引擎队列、DDR 32B/拍半双工 / 40R20W / 16 在飞 / 16B 突发、UB 32-bank 3 端口仲裁）。
> 对比维度：默认并发 vs `--no-overlap` 串行对照、精确数学 vs `--sfu=lut`（64 项 ROM LUT + 1 次牛顿）。

## 1. 全量验证汇总

| 目标 | 结果 | 备注 |
| --- | --- | --- |
| `check-easm` | **ALL PASS** | 20 条指令逐位断言、往返 `memcmp == 0`、18 负例 |
| `check-rtl` | **ALL PASS** | `test_ddr_model` + Verilator 5.032 严格 lint + Yosys 0.52 |
| `check-sim` | **ALL PASS** | 穷举 fp16 下 `EXP ≤ 1 ulp`, `RSQRT == 0 ulp`, `RCP ≤ 1 ulp`；事件并发加速 |
| `check-eclipse` | **30/30 PASS** | 全部 lit 测试迁移至 v0.3 语法 |
| `check-golden` | **ALL PASS** | `matmul` 0.000e+00、`argmax` 0/0、`attention` 0.999996 / 3.307e-04 |
| `check-accuracy` | **34/34 ALL PASS** | `down_proj_128` 1.000000 / 4.092e-04；`act_silu_128` 0 ulp；全 `hazard = ok` |
| `check-layer` | **ALL PASS** | 拆分两 kernel 单层 prefill + decode1/2（KV 逐位一致） |
| `check-layer-fused` | **ALL PASS** | 融合单层 prefill + decode1/2（KV 逐位一致，0 hazard） |

## 2. `--sfu=lut` 精度复核（vs 精确参考）

| Case | 指标 | 结果 |
| --- | --- | --- |
| `act_exp_128` | `ulp=1`, `special=0` | PASS |
| `act_rsqrt_128` | `ulp=0`, `special=0` | PASS |
| `act_silu_128` | `ulp=1`, `special=0` | PASS |
| `attention_128` | `cos=0.999996`, `err=3.307e-04` | PASS |
| `layer_fused prefill` | `cos=0.999999`, `err=6.527e-04` | PASS |
| `layer_fused decode1` | `cos=1.000000`, `err=5.981e-04` | PASS |
| `layer_fused decode2` | `cos=1.000000`, `err=5.928e-04` | PASS |

## 3. Qwen 融合单层性能计数器（v0.3 保守 `SYNC` 基线）

| 计数器 | `prefill` (默认) | `prefill` (`--no-overlap`) | `decode1/2` (默认) | `decode1/2` (`--no-overlap`) |
| --- | ---: | ---: | ---: | ---: |
| `perf_total_cycles` | **7,607,093** | 7,607,047 | **7,585,404** | 7,585,349 |
| `perf_dma_busy_cycles` | 5,018,396 (66.0%) | 5,018,396 | 4,997,156 (65.9%) | 4,997,156 |
| `perf_mte_busy_cycles` | 499,064 (6.6%) | 499,064 | 499,064 (6.6%) | 499,064 |
| `perf_cube_busy_cycles` | 1,963,396 (25.8%) | 1,963,396 | 1,963,396 (25.8%) | 1,963,396 |
| `perf_vec_busy_cycles` | 101,524 (1.3%) | 101,524 | 100,924 (1.3%) | 100,924 |
| `perf_ub_bank_stall_cycles` | 0 | 0 | 0 | 0 |
| `perf_ddr_stall_cycles` | 4,053,595 | 4,003,712 | 4,035,701 | 3,987,152 |
| `perf_sync_stall_cycles` | 7,551,329 | 7,565,838 | 7,530,974 | 7,544,140 |
| `perf_dma_bytes_useful` | 32,469,768 | 32,469,768 | 32,320,008 | 32,320,008 |
| `perf_dma_bytes_burst` | 32,469,824 | 32,469,824 | 32,320,064 | 32,320,064 |
| `perf_mac_active_ops` | 239,009,792 | 239,009,792 | 235,569,152 | 235,569,152 |
| `perf_mac_total_slots` | 239,009,792 | 239,009,792 | 239,009,792 | 239,009,792 |

## 4. 关键瓶颈观察（指导阶段 4 编译器优化）

1. **DMA 占 66%，DDR 延迟与在飞窗口是绝对大头**：单层搬运约 32.3 MB 权重与激活，其中 `perf_ddr_stall_cycles` 高达 4.05M 拍（占 `DMA_busy` 的 80%+）。突发利用率已达 `99.9998%`（16B 对齐非常干净），瓶颈在于 **重复搬运 + 未做双缓冲重叠**。
2. **保守 `SYNC` 吃掉了全部四队列并发**：当前 `overlap` 与 `--no-overlap` 周期基本持平（约 7.61M vs 7.61M），原因正是 2.6 为了保通在每步之间都插了 `SYNC`（`perf_sync_stall_cycles` 高达 7.55M）。阶段 4 改为 `SET_EVENT / WAIT_EVENT` 双缓冲接力后，可把 MTE / Cube / VU 完全藏到 DMA 背后。
3. **注：当前 `decode1/2` 仍沿用 `[16, hidden]` padding 形状**：`perf_mac_active_ops / perf_mac_total_slots` 在编译器视角显示 98.6%（因为 padding 行参与计算）；真正按 1 token 算有效利用率仅 `1/16 = 6.25%`。阶段 4 可结合 `base[0..7]` 跨 `pos` 复用与 `FIXPIPE_STORE` 融合进一步压缩总周期。
