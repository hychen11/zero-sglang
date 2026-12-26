# 一个 request 的哪些环节用到 CUDA graph

配套笔记：[kv_pool_padding_slot.md](kv_pool_padding_slot.md)（为什么需要 slot 0 这个垃圾桶）。

> **状态**：本项目的 CUDA graph 是 S9，还没写，现在所有 forward 都是 eager（逐个 op 由 CPU 提交）。
> 下面的"进图"指 S9 完成后的样子，按 ROADMAP 和 mini-sglang 的做法：只给 **decode** 录图。

## 结论

- CUDA graph 只覆盖 **decode 步里的模型 forward**：从 `input_ids` 到 `next_token_logits`。
- 调度、分配 slot、采样、判断结束、释放 KV 都在图外。
- 判断标准：**图里只有 GPU 操作**。重放时 Python 不执行，所以 `if`、列表操作、`alloc()` 不可能"在图里"。
- 代码写在哪个文件不重要。`memory_pool.py` 的 `alloc` 在图外，同一文件的 `set_kv_buffer` 产生的 GPU 写入在图内。

## 1. 全流程

例子：prompt 有 5 个 token，生成 3 个 token。

```text
服务启动   建 KV pool → 为 bs = 1, 2, 4, 8, ... 各录一张图（每档只录一次）
              │
请求到达   tokenize → add_request → waiting_queue                        图外
              │
第 1 步    prefill：一次算 5 个 token，得到第 1 个输出 token             eager，不用图
              │
第 2 步    decode：算 1 个 token，得到第 2 个输出 token                  forward 用图
第 3 步    decode：算 1 个 token，得到第 3 个输出 token                  forward 用图
              │
结束       check_finished → release_kv_cache                            图外
```

生成 N 个 token 需要 1 次 prefill（不切 chunk 时）加 N-1 次 decode，所以**输出越长，用图的步数占比越高**。图是启动时录好的，不是每个 request 来了再录；所有请求共用同一组图。

## 2. 放大一个 decode 步

| # | 做什么 | 代码 | 进图吗 |
|---|---|---|---|
| 1 | 选出这一步要跑的请求 | `Scheduler.get_next_batch_to_run` | 否 |
| 2 | 给每个请求分配 1 个新 slot，写进 `req_to_token` | `prepare_for_decode` → `alloc_for_decode` | 否 |
| 3 | 组装输入 tensor | `ForwardBatch.init_new` | 否 |
| 4 | 选 bucket，把输入拷进固定 buffer，尾部 padding | `CudaGraphRunner`（S9） | 否 |
| 5 | 准备 attention metadata | attention backend（S8） | 一般否，见第 5 节 |
| 6 | **`graph.replay()`：整个模型 forward** | `ModelRunner.forward` | **是** |
| 7 | 丢掉 padding 行：`logits[:真实 bs]` | `CudaGraphRunner`（S9） | 否 |
| 8 | 采样 | `ModelRunner.sample` | 否 |
| 9 | 把 token 拷回 CPU | `run_batch` 里的 `next_ids.tolist()` | 否 |
| 10 | 追加 token、判断结束、输出、释放 KV | `process_batch_result` | 否 |

第 8 步要特别注意：采样**也在 GPU 上跑**，但不在图里。"在 GPU 上"和"在图里"是两回事。放在图外是因为它的分支由请求参数决定，例如全 greedy 时直接 `argmax` 返回（`layers/sampler.py`）。

## 3. 放大第 6 步：图里有什么

```text
embed_tokens(input_ids)
每一层重复（Qwen3-0.6B 共 28 层）：
    layernorm
    qkv_proj → q, k, v → q/k norm → rotary(positions)
    set_kv_buffer:  k_buffer[layer][out_cache_loc] = k      ← 写 KV，v 同理
    attention:      读历史 KV，算注意力
    o_proj → layernorm → MLP
最后的 norm → lm_head → next_token_logits
```

`set_kv_buffer` 夹在每一层的中间，后面的 attention 要读它刚写的 KV，所以它跟着整个 forward 一起被录进去。

## 4. 录制和重放分别发生了什么

**录制（启动时，每个 bs 一次）**：Python 正常走一遍 forward，期间提交的 GPU kernel 被记录下来，连同参数：

- 输入、输出和 KV buffer 的 **GPU 地址**
- **形状**，例如写 KV 时固定写 bs 行
- 当时 Python 走的**分支**，以及 Python 数值（例如 `int`）

**重放（每个 decode 步）**：GPU 按顺序重跑这些 kernel。能变的只有**那些地址里的内容**。

以 3 个请求、bs=4 的图为例：

```text
固定 buffer          重放前由 CPU 发起拷贝
input_ids     [ a, b, c, 0 ]
positions     [ 7, 3, 9, 0 ]
out_cache_loc [ 6, 9, 12, 0 ]     ← 第 4 行是 padding，垃圾写进 slot 0
                  │
              replay()            ← 一次调用，代替逐个提交每层的 kernel
                  │
logits        [ A, B, C, 垃圾 ]   → 取 logits[:3] 去采样
```

由此得到几条约束：

| 约束 | 后果 |
|---|---|
| 地址固定 | 必须**拷进**固定 buffer，不能换一个新 tensor 传进去 |
| KV buffer 的地址也录进图了 | 必须先建好 KV pool 再录图，之后不能重新分配 `k_buffer` |
| 形状固定 | 按 bucket 录多张图，运行时向上 padding |
| 没有 Python | 不能写"是 padding 就跳过"，所以需要 slot 0 |
| 不能依赖 GPU 的值做 CPU 分支 | 图里不能有 `.item()`、`.tolist()` 这类同步 |

## 5. 找历史 KV：看 attention backend

decode 每行只输入 1 个 token，但每个请求的**历史长度不同，而且每步加 1**。这和"形状固定"并不矛盾：历史长度作为数据放在 tensor 里，由 kernel 自己读取并循环。

查 `req_to_token` 得到历史 slot 这件事，在哪里做取决于 backend：

| backend | `req_to_token` → slot 的查找 | 读 `k_buffer` 算注意力 |
|---|---|---|
| SGLang triton | 图内，kernel 直接拿 `req_to_token` | 图内 |
| SGLang / mini-sglang FlashInfer | 图外，重放前先整理成 indices 写进固定 buffer | 图内 |
| 本项目 `torch_native` | 不适合录图 | 不适合录图 |

`TorchNativeAttnBackend` 不能直接录图，因为它用 Python `for` 逐个请求处理，并用 `seq_lens_cpu[i]` 这个 Python 整数切片。录制时的长度会被写死，下一步历史变长后就错了。这也是 S9 依赖 S8（换 attention backend）的原因。

## 6. 为什么 decode 用图，prefill 不用

| | decode | prefill |
|---|---|---|
| 每个请求的 token 数 | 固定为 1 | 随 prompt 和缓存命中变化 |
| 需要录多少种形状 | 只按 bs 分档 | 还要按 token 总数分档 |
| 单步 GPU 计算量 | 小，CPU 提交 kernel 的开销占比高 | 大，提交开销容易被摊薄 |
| 收益 | 高 | 相对低，而且 padding 会浪费计算 |

CUDA graph 省的是 **CPU 逐个提交 kernel 的开销**，不会让单个 kernel 算得更快。

### upstream 的 prefill 也可以用图

mini-sglang 只给 decode 录图（`can_use_cuda_graph` 要求 `batch.is_decode`）。新版 SGLang 更进一步，在 CUDA 上 prefill 默认用 `breakable` 图：把 forward 切成多段，attention 等标记过的部分在段与段之间 eager 执行，其余部分按 token 数分档重放。

## 7. 什么时候 decode 也不用图

- 用参数关掉了 CUDA graph
- 当前 batch size 超过录过的最大 bs
- 在 CPU 上跑（例如单元测试）

这时走普通的 eager forward，结果应当一致（S9 的验收项），只是 CPU 开销更大。

## 8. 和你写的代码的关系

| 你写的 | 和图的关系 |
|---|---|
| `ReqToTokenPool.alloc / free`、allocator | 图外。可以放心用 Python list、`if`、`None` |
| `req_to_token` 这个 tensor | 内容每步更新；tensor 本身不要换，图可能记着它的地址 |
| `k_buffer` / `v_buffer` | 只在 `__init__` 分配一次，之后原地写 |
| `set_kv_buffer` | **会被录进图**。只做 GPU tensor 操作，不要 `.item()`、`.tolist()`，也不要按 `loc` 的值写 `if` |
| scheduler、radix tree、`release_kv_cache` | 图外 |

## 源码对照

SGLang 以 `1918da6349` 为准，路径相对 `python/sglang/srt/`：

- `model_executor/model_runner.py:2099` `_forward_raw`：依次尝试 decode 图、prefill 图，都不行就 eager
- `model_executor/model_runner.py:2209` `sample`：采样是 forward 之后的单独一步
- `model_executor/runner/decode_cuda_graph_runner.py`：`:1464` 录制，`:1620` 拷入输入，`:2154` 重放并裁掉 padding 行
- `model_executor/cuda_graph_config.py:119`：prefill 默认 backend

mini-sglang（最适合先读）：

- `python/minisgl/engine/graph.py`：`_capture_graphs`、`replay`、`pad_batch`
- `python/minisgl/engine/engine.py:191` `forward_batch`：选 replay 或 eager，然后采样
