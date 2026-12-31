# X4 基准：换 attention 后端（S8）之前

日期：2026-12-30。代码：`c50a392` + 未提交的 S7a（`radix_cache.py`）。

## 结论

- 完整 benchmark（256 条请求）：**594.7 tok/s**。
- 瓶颈是 `torch_native` 后端逐个请求循环算 attention，约占生成时间的 81%；组 decode batch（含分配 slot）不到 1%。
- 把 decode 补齐后每层一次算完，短请求快 3.5～4.6 倍，但完整 benchmark **反而慢了 30%**（413.9 tok/s）。只减少调用次数不够，还要避免补齐和抄 KV。

## 环境

RTX 5090（驱动 595.99.02），torch 2.9.1+cu130，Qwen3-0.6B，`page_size=1`，radix cache 开，chunked prefill 关。除注明外都是 bf16。每组只跑了一次（短请求的两组各重跑过一次，相差不到 3%）。

prompt 是随机 token，几乎没有公共前缀，所以这些数字**不反映 radix cache 的收益**（那是 X1）。

## 1. 完整 benchmark

```bash
python benchmark/offline/bench.py --engine scheduler
```

| 请求数 | 输入 token | 输出 token | 用时 | 输出吞吐 |
|---|---|---|---|---|
| 256（长度 100～1024） | 143,774 | 142,124 | 238.98 s | **594.7 tok/s** |

## 2. 时间花在哪

```bash
python benchmark/experiments/x4_attention_baseline.py --mode loop --profile \
    --num-seqs 64 --min-len 50 --max-len 200
```

总共 16.5 s（含 cProfile 开销），199 步 forward，decode 时平均每步约 39 个请求：

| 部分 | 累计用时 | 占比 |
|---|---|---|
| attention（`forward_decode`） | 13.34 s | 81% |
| `update_running_batch`（组 decode batch、分配 slot） | 0.11 s | 0.7% |

decode 一共调用了 215,712 次 SDPA，平均每个请求每层 62 µs。每个 token 要过 28 层：62 µs × 28 ≈ 1.7 ms，约 580 tok/s，和第 1 节的实测一致。所以这个实现里，加大 batch 不会提高吞吐。

## 3. 逐个算 vs 补齐后一次算

`padded` 只替换 decode：把每个请求的 KV 补齐到最长的那个，加 mask，每层调用一次 SDPA。只用于实验，没有放进 `zsgl/`。

```bash
python benchmark/experiments/x4_attention_baseline.py --num-seqs 64 --min-len 50 --max-len 200
python benchmark/experiments/x4_attention_baseline.py --num-seqs 32 --min-len 20 --max-len 80 --dtype float32
python benchmark/experiments/x4_attention_baseline.py --mode padded
```

| 负载 | loop | padded | 提升 | 输出一致的请求 |
|---|---|---|---|---|
| 64 条，50～200，bf16 | 519.3 tok/s | 1806.8 tok/s | 3.5× | 50 / 64 |
| 32 条，20～80，fp32 | 286.8 tok/s | 1326.3 tok/s | 4.6× | 32 / 32 |
| 256 条，100～1024，bf16 | 594.7 tok/s | 413.9 tok/s（343.37 s） | **0.70×** | 未比较 |

- bf16 下有 14 条输出不同，fp32 下全部一致，推测是舍入差异，没有进一步确认。
- 第三行变慢，推测是因为每层每步都要抄一份全部请求的历史 KV，而且都补齐到最长的那条；请求越多、越长，代价越大。没有单独测量。两个数字来自两次运行，`--mem-fraction-static` 分别是 0.85（loop）和 0.4（padded）。

## 下一步

S8 接入 FlashInfer 后，用第 1 节的命令重跑，和 594.7 tok/s 对比。
