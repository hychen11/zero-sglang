# X4：attention 后端（S8），FlashInfer 对比 `torch_native`

日期：2027-01-01。代码：本报告所在提交。

## 结论

- 完整 benchmark：**5849.8 tok/s**，是换后端之前（578.4）的 **10.1 倍**，S6 之前的 baseline（594.7）的 9.8 倍。
- 精度没有损失：和 fp32 结果相比，FlashInfer 与 `torch_native` 的误差一样大。
- 瓶颈变了：attention 从约 81% 降到约 10%，现在主要是 Python 逐层下发 kernel，下一步是 S9（CUDA graph）。
- chunked prefill 切到 2048 时，显存增量从 548 MiB 降到 70 MiB，吞吐只降 4%。但 decode 的最长停顿仍没有改善。

## 环境

RTX 5090（驱动 595.99.02），torch 2.9.1+cu130，flashinfer-python 0.7.8.post1，Qwen3-0.6B，bf16，`page_size=1`。FlashInfer 的 kernel 首次使用要编译，每个约 10 s，不计入下面的时间。

## 1. 完整 benchmark

```bash
python benchmark/offline/bench.py --engine scheduler
```

256 条，输入 143,774、输出 142,124 token，不开 chunk。

| 后端 | 用时 | 输出吞吐 |
|---|---|---|
| `torch_native`，S6 之前（1 次） | 238.98 s | 594.7 tok/s |
| `torch_native`，S6 之后（1 次） | 245.71 s | 578.4 tok/s |
| `flashinfer`（3 次，取中位数） | 24.30 s | **5849.8 tok/s**（5738.7 / 5849.8 / 6008.4） |

## 2. 精度

FlashInfer 没有 fp32 的 kernel，所以两个后端都用 bf16 跑，再分别和 fp32 的 `torch_native` 比。

| | FlashInfer | torch_native |
|---|---|---|
| 单次 attention 输出的最大误差（随机输入） | 0.0125 | 0.0125 |
| 生成的 token 离 fp32 最优 logit 的最大差距 | 0.127 | 0.133 |
| 704 个 token 中不是 fp32 首选的 | 4～7 | 6～9 |

后两行覆盖 `page_size` 1 / 16、chunk 关 / 128、radix 开 / 关共 8 种配置，见 `tests/managers/test_scheduler_flashinfer.py`。

ROADMAP 原来的标准是两个后端直接相减小于 1e-2。两者都是 bf16 时这达不到：数值在 [2, 4) 时 bf16 的最小刻度就是 0.0156，实测相差最多正好一格。所以测试改为各自和 fp32 比。

## 3. 时间花在哪

64 条、长度 50～200，用 cProfile（含其开销），共 3.34 s、199 步 forward：

| 部分 | 累计用时 | 占比 |
|---|---|---|
| 整个 `forward` | 2.86 s | 85% |
| 其中 attention | 0.33 s | 10% |
| 组 `ForwardBatch`（含 FlashInfer 的 plan 0.16 s） | 0.27 s | 8% |
| 组 decode batch、分配 slot | 0.12 s | 3% |
| 等 GPU 结果（`tolist`） | 0.04 s | 1% |

最后几乎不用等 GPU，说明是 CPU 下发跟不上。

## 4. chunked prefill

命令和负载同 [x4_chunked_prefill.md](x4_chunked_prefill.md)，每组 3 次取中位数。

| chunk | 最慢的 prefill step | 峰值显存增量 | decode 间隔 p50 | decode 间隔最大 | 吞吐 |
|---|---|---|---|---|---|
| 不切 | 221 ms | 548 MiB | 11.5 ms | **235 ms** | **544.7 tok/s** |
| 2048 | 42 ms | 70 MiB | 11.5 ms | 276 ms | 524.1 tok/s |
| 512 | 13 ms | 18 MiB | 11.5 ms | 399 ms | 463.7 tok/s |
| 128 | 14 ms | 9 MiB | 11.4 ms | 1516 ms | 232.9 tok/s |

- 上一份报告里"切块后 prefill 总时间变长约 7 倍"的问题，在 2048 时基本消失（221 → 264 ms）。
- 512 和 128 的单步耗时差不多，此时一步的固定开销占了大头，再切小只会增加步数。
- 最长停顿仍随切块变长：有 `chunked_req` 时 decode 要等所有块算完。要改善需要 mixed chunk，和后端无关。

## 没有做

FlashAttention（FA3 只支持 SM90，本机跑不了）和 TRT-LLM 后端。
