# 执行：CUDA graph 和 kernel fusion

对应代码：`python/zsgl/model_executor/cuda_graph_runner.py`、`python/zsgl/layers/attention/flashinfer_backend.py`，实验 `benchmark/experiments/x4_kernel_fusion.py`。

相关笔记：slot 0 见 [kv_cache.md](kv_cache.md) 第 2 节。性能数据见 [x4_cuda_graph.md](../benchmark/results/x4_cuda_graph.md)。

| | 解决什么 | kernel 数量 | 状态 |
|---|---|---|---|
| CUDA graph（第 1 节） | CPU 逐个下发 kernel 太慢 | 不变 | 已使用，默认开启 |
| kernel fusion（第 2 节） | 小 kernel 太多 | 变少 | 只做了实验 |

## 1. CUDA graph：把 decode 录下来重放

### 结论

- 启动时用 `torch.cuda.CUDAGraph` 把 decode 的 forward **录**一遍，之后每步**重放**。没有用 `torch.compile`，也没有编译或融合任何 kernel。
- 省下的是 CPU 逐个下发 kernel 的时间：一步 decode 有 1785 个 kernel，重放只需要一次调用。单个 kernel 不会变快。
- 只覆盖 **decode 的模型 forward**：从 `input_ids` 到 `next_token_logits`。调度、分配 slot、采样、释放 KV 都在图外。
- 判断标准：**图里只有 GPU 操作**。重放时 Python 不执行，所以 `if`、列表操作、`alloc()` 不可能在图里。
- 单请求 decode 从 10.66 ms 降到 3.31 ms（3.2 倍）。数据见 [x4_cuda_graph.md](../benchmark/results/x4_cuda_graph.md)。

### 1.1 一个请求里哪些环节进图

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

#### 放大一个 decode 步

| # | 做什么 | 代码 | 进图吗 |
|---|---|---|---|
| 1 | 选出这一步要跑的请求 | `Scheduler.get_next_batch_to_run` | 否 |
| 2 | 给每个请求分配 1 个新 slot，写进 `req_to_token` | `prepare_for_decode` → `alloc_for_decode` | 否 |
| 3 | 组装输入 tensor | `ForwardBatch.init_new` | 否 |
| 4 | 选 bucket，把输入拷进固定 buffer，尾部 padding | `CudaGraphRunner.replay` | 否 |
| 5 | 准备 attention metadata | `FlashInferAttnBackend.init_graph_metadata` | 否，见第 1.4 节 |
| 6 | **`graph.replay()`：整个模型 forward** | `ModelRunner.forward` | **是** |
| 7 | 丢掉 padding 行：`logits[:真实 bs]` | `CudaGraphRunner.replay` | 否 |
| 8 | 采样 | `ModelRunner.sample` | 否 |
| 9 | 把 token 拷回 CPU | `run_batch` 里的 `next_ids.tolist()` | 否 |
| 10 | 追加 token、判断结束、输出、释放 KV | `process_batch_result` | 否 |

第 8 步要特别注意：采样**也在 GPU 上跑**，但不在图里。"在 GPU 上"和"在图里"是两回事。放在图外是因为它的分支由请求参数决定，例如全 greedy 时直接 `argmax` 返回（`layers/sampler.py`）。

#### 放大第 6 步：图里有什么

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

### 1.2 录制：启动时做一次

```text
init_memory_pool        KV pool 建好，地址从此不变
  └─ CudaGraphRunner
       ├─ 分配固定 buffer：input_ids、positions、out_cache_loc、logits，以及页表
       └─ 对 bs = 256, 248, ..., 8, 4, 2, 1 各做一次：
            1. 填假输入（每行都是 padding）并 plan
            2. 先 eager 跑一遍
            3. 在 torch.cuda.graph(...) 里再跑一遍，录下来
```

| 细节 | 原因 |
|---|---|
| 先跑一遍再录 | 首次运行可能要编译 kernel、做初始化，这些不能录进图 |
| 从大到小录，共用一个显存池 | 小图可以复用大图的临时显存 |
| 所有图共用一个 `logits` buffer | 否则每张图都要留一份 `bs × vocab` 的输出 |

`max_bs=256` 时录 35 张图，用时 1.3 s，显存 0.88 GiB。这部分显存在 KV pool **之后**分配，用的是 `mem_fraction_static` 留下的余量。显存紧张时调小 `--cuda-graph-max-bs`。

图里记下的是：输入、输出和 KV buffer 的 **GPU 地址**，**形状**，以及当时 Python 走的**分支**和数值。以后能变的只有那些地址里的**内容**。

### 1.3 重放：每个 decode 步

3 个请求，用 bs=4 的图：

```python
bs = 4                                       # 大于等于 3 的最小一档
self.input_ids[:3].copy_(fb.input_ids)       # 拷进固定 buffer，positions、out_cache_loc 同理
self.input_ids[3:4].zero_()                  # padding 行
self.attn_backend.init_graph_metadata(...)   # 页表和 plan
self.graphs[4].replay()
return LogitsProcessorOutput(self.logits[:3])
```

返回的是共用 buffer 的 view，下一次重放会覆盖它，所以要先采样。现在的流程是 forward 后马上采样，没有问题；S10（overlap）要留意这一点。

固定 buffer 里的内容：

```text
input_ids     [ a, b, c, 0 ]
positions     [ 7, 3, 9, 0 ]
out_cache_loc [ 6, 9, 12, 0 ]     第 4 行是 padding，垃圾写进 slot 0
logits        [ A, B, C, 垃圾 ]   只取前 3 行去采样
```

### 1.4 attention 后端

decode 每行只输入 1 个 token，但每个请求的**历史长度不同，而且每步加 1**。这和"形状固定"并不矛盾：历史长度作为数据放在 tensor 里，由 kernel 自己读取并循环。

查 `req_to_token` 得到历史 slot 这件事，在哪里做取决于 backend：

| backend | `req_to_token` → slot 的查找 | 读 `k_buffer` 算注意力 |
|---|---|---|
| SGLang triton | 图内，kernel 直接拿 `req_to_token` | 图内 |
| 本项目 / SGLang / mini-sglang 的 FlashInfer | 图外，重放前先整理成 indices 写进固定 buffer | 图内 |
| 本项目 `torch_native` | 不适合录图 | 不适合录图 |

`TorchNativeAttnBackend` 不能直接录图，因为它用 Python `for` 逐个请求处理，并用 `seq_lens_cpu[i]` 这个 Python 整数切片。录制时的长度会被写死，下一步历史变长后就错了。这也是 S9 依赖 S8（换 attention backend）的原因：decode 用 `torch_native` 时不录图。

#### FlashInfer 怎么配合

| | eager | 图 |
|---|---|---|
| wrapper | 一个，batch size 随意 | 每个 bs 一个，batch size 固定 |
| 页表 | 每步传新的 tensor | `plan` 拷进固定 buffer |
| `plan` | 每步一次 | 每步一次，在图**外** |

- `plan` 根据每个请求的历史长度分配工作，含 CPU 逻辑，录不进图。它把结果写进固定地址，图里的 kernel 去那里读，所以历史变长也没问题。
- 页表 buffer 按 `max_bs × 每个请求最多的页数` 分配。不能按 KV pool 的大小分配：多个请求可能共用同一批页，加起来会超过 pool。
- padding 行当作"只有 1 个 token、在第 0 页"的请求。

`init_forward_metadata`（eager 的 plan）从 `ForwardBatch.init_new` 移到了 `ModelRunner.forward`，确定走 eager 才做，否则重放时会多 plan 一次。

### 1.5 为什么 decode 用图，prefill 不用

| | decode | prefill |
|---|---|---|
| 每个请求的 token 数 | 固定为 1 | 随 prompt 和缓存命中变化 |
| 需要录多少种形状 | 只按 bs 分档 | 还要按 token 总数分档 |
| 单步 GPU 计算量 | 小，CPU 提交 kernel 的开销占比高 | 大，提交开销容易被摊薄 |
| 收益 | 高 | 相对低，而且 padding 会浪费计算 |

CUDA graph 省的是 **CPU 逐个提交 kernel 的开销**，不会让单个 kernel 算得更快。

#### upstream 的 prefill 也可以用图

mini-sglang 只给 decode 录图（`can_use_cuda_graph` 要求 `batch.is_decode`）。新版 SGLang 更进一步，在 CUDA 上 prefill 默认用 `breakable` 图：把 forward 切成多段，attention 等标记过的部分在段与段之间 eager 执行，其余部分按 token 数分档重放。

### 1.6 什么时候 decode 也不用图

- 用 `--disable-decode-cuda-graph` 关掉了，或者在 CPU 上跑（例如单元测试）
- decode 后端是 `torch_native`
- 当前 batch size 超过录过的最大值（`--cuda-graph-max-bs`）
- 需要 `return_full_logits`，或者用的不是录图时的那个 KV pool

前两种根本不录图，后两种由 `can_run` 判断。这时走普通的 eager forward，只是 CPU 开销更大。

### 1.7 一次 token 不一致：看起来像 graph 的 bug，其实不是

**现象**。最初的测试要求生成的 token 完全相同：11 条请求，先开着图连跑两遍，再关掉图跑一遍，三次结果要一样。测试失败，有请求从中间某个 token 开始不同。

**排查**。两遍之间、开关之间，各只改一个条件（`page_size` 1 和 16 都测了）：

| 对比 | radix cache | token |
|---|---|---|
| 开图 / 关图 | 开或关，两边相同 | 全部一致 |
| 第 1 遍 / 第 2 遍 | 关 | 全部一致 |
| 第 1 遍 / 第 2 遍，开图 | 开 | 1～2 条不一致 |
| 第 1 遍 / 第 2 遍，**关图** | 开 | **同样的 1～2 条不一致** |

所以和图无关，原因是第 2 遍命中了 radix cache：

```text
第 1 遍：没有缓存，prefill 一次算 659 个 token
第 2 遍：命中缓存，prefill 只算 11 个 token（page_size=1，每个请求 1 个）
```

**为什么会这样**。数学上两种算法结果相同，但输入的行数变了，GPU 算出的末几位可能不同：浮点加法换个顺序，舍入就不同，例如 `(0.1 + 0.2) + 0.3` 和 `0.1 + (0.2 + 0.3)` 不相等。bf16 只有约 3 位有效数字，差别更明显。平时看不出来；两个候选 token 几乎打平时，会选到另一个，后面的文字也跟着变。具体是哪个算子造成的，没有逐个确认。

**补齐也会改变行数**。3 个请求补成 4 行时，logits 和直接算 3 行最多差 0.31；5 补到 6 时没有差别。这次测试里没有因此换 token，但有可能发生。补齐到**相同**行数后，重放和 eager 逐位相等。

**测试怎么改**。现在每个 decode 步都拿重放的 logits，和补齐到相同 bs 的 eager 比，要求逐位相等。它只检查图本身，也比比较 token 更严格：logits 错了一点、但 token 没变的情况也能发现。

**教训**。比较两次生成的结果时，要保证只有一个条件不同，缓存状态也算条件。

### 1.8 约束和容易写错的地方

| 约束 | 写错会怎样 |
|---|---|
| 输入要**拷进**固定 buffer | 传新 tensor 进去，图读到的还是旧内容，不报错 |
| 先建 KV pool 再录图，之后不能重新分配 `k_buffer` | 图会写到旧地址 |
| 形状固定，按 bs 分档，向上补齐 | |
| 补齐的行写 slot 0，`out_cache_loc` 尾部要清零 | 会写进上一批请求的 slot |
| 图里不能有 `.item()`、`.tolist()` | 录制时不允许同步 |
| 图里不能按 Python 数值写 `if` | 录制时走了哪个分支，以后永远走那个 |

所以 `set_kv_buffer` 只能做 GPU tensor 操作，它会被录进图。`alloc` / `free`、scheduler、radix tree 都在图外，可以放心用 Python。

### 1.9 S9 改了哪些文件

| 文件 | 改动 |
|---|---|
| `cuda_graph_runner.py`（新） | `CudaGraphRunner`：录制、`can_run`、`replay` |
| `base_attn_backend.py` | `supports_cuda_graph`、`init_cuda_graph_state`、`init_graph_metadata` |
| `flashinfer_backend.py` | 实现上面三个；`build_page_table` 支持 padding 行 |
| `attention_registry.py` | `HybridAttnBackend` 把它们转给 decode 后端 |
| `model_runner.py` | 建好 KV pool 后录图；`forward` 里选重放还是 eager |
| `forward_batch_info.py` | `init_new` 不再做 plan；`seq_lens` 改为一次 `.tolist()` |
| `server_args.py` | `--disable-decode-cuda-graph`、`--cuda-graph-max-bs`（默认 256） |

### 源码对照

SGLang 以 `1918da6349` 为准，路径相对 `python/sglang/srt/`：

- `model_executor/model_runner.py:2099` `_forward_raw`：依次尝试 decode 图、prefill 图，都不行就 eager
- `model_executor/model_runner.py:2209` `sample`：采样是 forward 之后的单独一步
- `model_executor/runner/decode_cuda_graph_runner.py`：`:1464` 录制，`:1620` 拷入输入，`:2154` 重放并裁掉 padding 行
- `model_executor/cuda_graph_config.py:119`：prefill 默认 backend

mini-sglang（最适合先读）：

- `python/minisgl/engine/graph.py`：`_capture_graphs`、`replay`、`pad_batch`
- `python/minisgl/engine/engine.py:191` `forward_batch`：选 replay 或 eager，然后采样

## 2. Kernel fusion：把多个 kernel 合成一个

实验代码：`benchmark/experiments/x4_kernel_fusion.py`。**引擎没有使用融合**，这里只记录做法和效果。

### 结论

- CUDA graph 让**下发**变快，kernel 数量不变；fusion 让 **kernel 变少**。两者可以叠加。
- Python 层面最简单的做法是对小函数用 `torch.compile`，它会生成融合后的 kernel。
- 只融合 RMSNorm 和 RoPE，每步 kernel 从 1785 个降到 658 个。加上 CUDA graph，单请求 decode 从 3.34 ms 降到 2.07 ms。
- 只融合、不用图，反而变慢：10.70 → 16.41 ms。

### 2.1 为什么有这么多 kernel

PyTorch eager 模式下，基本上每个算子就是一个 kernel。以 RMSNorm 为例：

```python
x32 = x.to(torch.float32)                                             # 1 个
x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)      # 5 个
return weight * x32.to(x.dtype)                                       # 2 个
```

一共 8 个。每个 kernel 都要下发一次，还要把中间结果写回显存，下一个再读出来。融合以后，一个 kernel 读一次 `x`，在寄存器里算完，只写最后的结果。

Qwen3 每层有 4 个 RMSNorm，RoPE 也由十几个小算子组成，这两处占了大部分 kernel，所以先融合它们。

### 2.2 三种做法

| 做法 | 怎么写 | 特点 |
|---|---|---|
| `torch.compile` 小函数 | 一行，见第 2.3 节 | 简单；自动融合逐元素算子，matmul 和 attention 一般不会合进去 |
| 调用现成的融合 kernel | 例如 FlashInfer 的 attention，本项目已在用 | 最快，但只有常见的算子有 |
| 自己写 kernel | Triton 或 CUDA | 最灵活，工作量最大；SGLang 有一部分 attention 是用 Triton 写的 |

FlashInfer 的 attention 本身就是一种融合：查页表、读 KV、点积、softmax、加权求和都在一个 kernel 里。

### 2.3 用 `torch.compile` 融合

把计算写成只依赖 tensor 的纯函数，再编译：

```python
def rms_norm(x, weight, eps):
    x32 = x.to(torch.float32)
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x32.to(x.dtype)

norm_c = torch.compile(rms_norm, dynamic=True)     # dynamic：bs 变化时尽量不重新编译
```

`torch.compile` 分两步：Dynamo 把 Python 函数变成计算图，Inductor 把相邻的逐元素算子合并，生成 Triton kernel。

只编译小函数，不编译整个模型：attention 后端有页表、plan 这些 Python 逻辑，整体编译容易中断或反复重编译。

### 2.4 和 CUDA graph 叠加

顺序是**先融合，再录图**。图录下的是融合后的 kernel：

```text
eager             1785 个 kernel，逐个下发
fusion            658 个 kernel，逐个下发，每次调用还要做检查
CUDA graph        1785 个 kernel，一次下发
fusion + graph    658 个 kernel，一次下发
```

每个 decode step 的耗时（ms）：

| bs | eager | 只融合 | 只用图 | 融合 + 图 |
|---|---|---|---|---|
| 1 | 10.70 | 16.41 | 3.34 | **2.07** |
| 32 | 12.01 | 18.18 | 4.65 | **3.15** |
| 128 | 13.24 | 19.81 | 7.62 | **6.13** |

- 只融合反而慢：编译过的函数每次调用都要检查输入是否还符合编译时的条件，每步要调用一百多次。这部分开销在 CPU 上，重放时没有 Python，也就没有了。
- bs 越大收益比例越小，因为 matmul 和 attention 占的时间变多，它们没有被融合。

### 2.5 还能继续融合吗

一层 decode 里：

| 部分 | 状态 |
|---|---|
| RMSNorm（含 q_norm、k_norm）、RoPE | 实验里已融合 |
| 残差 `add` + RMSNorm，查 cos/sin 表 + RoPE，`silu` + `mul` | 还能合并 |
| attention | FlashInfer 已经是融合好的一个 kernel |
| 矩阵乘 | 单个大 kernel，一般合不进去 |

能省多少，看小 kernel 占多少 GPU 时间。用 torch profiler 统计 10 个 decode step，取每步平均的 kernel 时间：

| 场景 | 融合前 | 融合后 | 融合后剩下的小 kernel |
|---|---|---|---|
| bs=1，prompt 128 | 3.02 ms | 1.70 ms | 约 0.5 ms |
| bs=128，prompt 128 | 5.03 ms | 3.45 ms | 约 0.9 ms |
| bs=128，prompt 700 | 10.21 ms | 8.59 ms | 约 0.9 ms |

最后一列就是继续融合的上限。最后一行里 attention 占融合前的 63%（6.4 ms），主要是从显存读历史 KV：

```text
128 个请求 × 约 710 token × 112 KiB ≈ 10.4 GB
显存带宽约 1.79 TB/s → 至少 5.8 ms
```

这些数据每步都得读，fusion 省不掉。所以请求多、上下文长时，瓶颈是显存带宽，不是 kernel 数量。

### 2.6 为什么还没放进引擎

- **输出会变**。融合后 bs=32 只有 20 条、bs=128 只有 72 条和原来完全相同。很可能是因为融合后中间结果不再逐步舍入到 bf16，但没有确认，也还没有和 fp32 比过精度。
- 启动时要编译，会变慢。

要正式使用，先像 S8 那样和 fp32 比较误差，确认不比现在差，再加一个开关。
