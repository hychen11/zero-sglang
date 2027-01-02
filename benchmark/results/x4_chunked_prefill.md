# X4：chunked prefill（S6），attention 后端为 `torch_native`

日期：2027-01-01。代码：`a22b6d9` + 默认引擎改为 `scheduler`（本报告所在提交）。

## 结论

- 不开 chunk 时，完整 benchmark 是 **578.4 tok/s**，S6 之前是 594.7（-2.7%）。两边都只跑了一次，此前同一组重跑也有接近 3% 的差别，而且 S6 之后那次运行期间还执行过几条很短的 CPU 命令，所以看不出 S6 拖慢了原来的路径。
- 切块确实限制了**单个 prefill step** 的耗时：236 ms（不切）→ 97 ms（512）→ 36 ms（128）。
- 但在现在的实现里，切块**没有改善 decode 请求的等待，反而更差**：最长停顿从 266 ms 变成 1.7～2.6 s，吞吐下降 44%～57%。默认应保持关闭。
- 显存也不是切了就省：只有 128 比不切低，2048 反而是不切的 4.3 倍。

## 环境

RTX 5090（驱动 595.99.02），torch 2.9.1+cu130，Qwen3-0.6B，bf16，`page_size=1`。

## 1. 完整 benchmark（不开 chunk）

```bash
python benchmark/offline/bench.py --engine scheduler
```

| 版本 | 用时 | 输出吞吐 |
|---|---|---|
| S6 之前（[x4_attention_baseline.md](x4_attention_baseline.md)） | 238.98 s | 594.7 tok/s |
| S6 之后 | 245.71 s | 578.4 tok/s |

负载相同：256 条，输入 143,774、输出 142,124 token。

## 2. 不同的 chunk 大小

8 个短请求（32 输入、64 输出）正在 decode，第 20 步到达 2 个长 prompt（各 8000 token，输出 8）。radix cache 关，先 warmup，每组跑 3 次取中位数，3 次的吞吐相差不到 2%。

```bash
python benchmark/experiments/x4_chunked_prefill.py
```

| chunk | prefill 步数 | 最慢的 prefill step | 峰值显存增量 | decode 间隔 p50 | decode 间隔最大 | 长 prompt 都出首 token | 吞吐 |
|---|---|---|---|---|---|---|---|
| 不切 | 2 | 236 ms | 567 MiB | 23.8 ms | **266 ms** | 236 ms | **293.8 tok/s** |
| 2048 | 9 | 327 ms | 2425 MiB | 23.6 ms | 1715 ms | 1686 ms | 163.7 tok/s |
| 512 | 33 | 97 ms | 835 MiB | 23.5 ms | 1727 ms | 1699 ms | 162.7 tok/s |
| 128 | 127 | 36 ms | 403 MiB | 23.5 ms | 2640 ms | 2612 ms | 126.6 tok/s |

"峰值显存增量"是运行中的峰值减去空闲时（权重和 KV 池）的占用。

## 3. 为什么没有变好

- **decode 仍要等所有块算完。** 有 `chunked_req` 时每一步都是 prefill，中间不插入 decode，所以停顿等于全部块的总时间，不是一块的时间。要改善它，需要像 SGLang 的 mixed chunk 那样，把 decode 和 chunk 放进同一个 batch。
- **切块后 prefill 的总时间变长约 7 倍**（236 ms → 1.7 s）。推测原因在 `torch_native`：没有前缀时它用 `is_causal=True`；第二块起有前缀，要另建一个 `[块长, 总长]` 的 mask 传给 SDPA，走的是更慢、更占显存的路径。这也能解释 2048 的显存为什么最高。没有单独测量。

## 下一步

S8 换成 FlashInfer 后用同样的命令重跑，第二条应当会改变；第一条和后端无关。
