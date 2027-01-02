# X4：CUDA graph（S9）

日期：2027-01-01。代码：本报告所在提交。

## 结论

- decode 每步快 **1.7～3.2 倍**，单请求从 10.66 ms 降到 3.31 ms，超过 ROADMAP 要求的 1.5 倍。
- 完整 benchmark：**7409.0 tok/s**，比 S8（5849.8）高 27%。
- 补齐到相同 batch size 后，重放和 eager 的 logits 逐位相等。
- 瓶颈从 CPU 转到了 GPU：约 74% 的时间在等 GPU 结果。

## 环境

RTX 5090，torch 2.9.1+cu130，flashinfer-python 0.7.8.post1，Qwen3-0.6B，bf16，`page_size=1`。录 35 张图（bs ≤ 256）用时 1.3 s，显存 0.88 GiB。

## 1. decode 每步耗时

```bash
python benchmark/experiments/x4_cuda_graph.py
```

prompt 128、输出 128 token，关 radix cache；每次取各步的中位数，再取 3 次的中位数。同一个进程里切换开关。

| bs | eager | CUDA graph | 加速 | 输出相同的请求 |
|---|---|---|---|---|
| 1 | 10.66 ms | 3.31 ms | 3.22× | 1/1 |
| 8 | 11.41 ms | 4.03 ms | 2.83× | 8/8 |
| 32 | 11.79 ms | 4.66 ms | 2.53× | 32/32 |
| 128 | 13.26 ms | 7.68 ms | 1.73× | 128/128 |

这四个 bs 都正好有对应的图，不需要补齐。bs 越大，GPU 计算占比越高，加速越小。

## 2. 完整 benchmark

```bash
python benchmark/offline/bench.py
```

256 条，输入 143,774、输出 142,124 token，各 3 次。

| | 输出吞吐（中位数） | 各次 |
|---|---|---|
| S8，没有图 | 5849.8 tok/s | 5738.7 / 5849.8 / 6008.4 |
| S9，有图 | **7409.0 tok/s** | 7407.8 / 7409.0 / 7456.4 |

提升比单步小，因为这里 batch 大，还包含 prefill。

## 3. 时间花在哪

同一负载用 cProfile（含其开销），共 20.3 s、1373 步，其中 1321 步是 decode：

| 部分 | 累计用时 | 占比 |
|---|---|---|
| 等 GPU 结果（`tolist`） | 15.06 s | 74% |
| `forward`，含 52 步 eager prefill | 2.67 s | 13% |
| 组 decode batch、分配 slot | 1.87 s | 9% |

S8 的 profile 用的是另一个更小的负载，比例不能直接比较。

## 4. 叠加 kernel fusion（实验，未放进引擎）

```bash
python benchmark/experiments/x4_kernel_fusion.py
```

用 `torch.compile` 融合 RMSNorm 和 RoPE，每步 kernel 从 1785 个降到 658 个。

| bs | 只用图 | 融合 + 图 | 输出相同的请求 |
|---|---|---|---|
| 1 | 3.34 ms | 2.07 ms | 1/1 |
| 32 | 4.65 ms | 3.15 ms | 20/32 |
| 128 | 7.62 ms | 6.13 ms | 72/128 |

输出有变化，需要先和 fp32 比较精度。做法见 [notes/kernel_fusion.md](../../notes/kernel_fusion.md)。

## 没有做

ROADMAP 里的 nsys launch gap 没有测，用每步耗时和 profile 代替。
