# 总览：一个请求从进来到返回文字

先读这篇，再读其他几篇。例子里的数字都是用 Qwen3-0.6B 实际跑出来的。

## 结论

- 引擎只认 token id。**文字 ↔ token** 的转换在引擎外面做（HTTP 服务或离线 `Engine`）。
- 引擎是一个循环：每次 `step()` 选一批请求，跑一次模型，每个请求得到 1 个 token。
- 一个请求在引擎里就是一个 `Req` 对象，从 `add_request` 活到结束。`ScheduleBatch` 和 `ForwardBatch` 是每步临时拼给模型用的。
- 输出 N 个 token = 1 次 prefill + (N - 1) 次 decode（不分块时）。

## 1. 整体流程

```text
"The capital of France is"
   │  tokenize                                  entrypoints/http_server.py 或 engine.py
   ▼
GenerateRequest(rid, input_ids, max_new_tokens, ...)
   │  Scheduler.add_request：检查长度，建 Req      managers/scheduler.py
   ▼
waiting_queue
   │
   │  ┌──────────────── step()，循环到全部结束 ────────────────┐
   ▼  ▼                                                      │
① 选一批    get_next_batch_to_run                            │   scheduler.md
   │          要 prefill → 查 prefix cache                     │   radix_cache.md
   │          分配 KV slot                                     │   kv_cache.md
   ▼                                                         │
② 跑模型    run_batch                                        │   execution.md
   │          ForwardBatch → forward → 采样                    │
   ▼                                                         │
③ 处理结果  process_batch_result                             │   scheduler.md
   │          追加 token，结束了就释放 KV                        │
   ├─────────────────────────────────────────────────────────┘
   ▼
StepOutput(rid, token_id, finished, finish_reason)
   │  detokenize
   ▼
" Paris. The"
```

两个入口用的是同一个引擎：

| 入口 | 谁在调用 `step()` | 怎么拿到输出 |
|---|---|---|
| `Engine.generate`（离线） | 当前线程，`run_to_completion` 循环 | 全部跑完后一起 decode |
| HTTP 服务（`python -m zsgl`） | `EngineLoop` 的后台线程 | 每个请求一个队列，逐个 token 转成文字，可以流式返回 |

HTTP 服务里还有两件事在引擎外面做：

- **stop 字符串**：引擎只认 `stop_token_ids` 和 EOS。匹配到 stop 字符串时，由 HTTP 层截断文字，再 abort 这个请求。
- **客户端断开**：HTTP 层调用 `abort(rid)`，引擎释放它的 KV。

## 2. 完整例子

prompt 是 `The capital of France is`，5 个 token，输出 3 个，`page_size=1`。

```text
input_ids = [785, 6722, 315, 9625, 374]
             The  capital  of  France  is
```

### 请求 A：没有缓存

每一步送进模型的：

| 步 | 类型 | `input_ids` | `positions` | `out_cache_loc`（KV 写到哪） | 采样得到 |
|---|---|---|---|---|---|
| 1 | prefill | 785, 6722, 315, 9625, 374 | 0～4 | 1～5 | 12095（` Paris`） |
| 2 | decode | 12095 | 5 | 6 | 13（`.`） |
| 3 | decode | 13 | 6 | 7 | 576（` The`），结束 |

同时 `Req` 的字段：

| 字段 | 刚加入 | 第 1 步 forward 前 | 第 2 步 forward 前 | 第 3 步 forward 前 | 结束后 |
|---|---|---|---|---|---|
| `output_ids` | `[]` | `[]` | `[12095]` | `[12095, 13]` | `[12095, 13, 576]` |
| `fill_ids` | `[]` | prompt 的 5 个 | 不变 | 不变 | 全部 8 个 |
| `extend_input_len` | 0 | 5 | 5（不再使用） | 5（不再使用） | 5（不再使用） |
| `req_pool_idx` | `None` | 0 | 0 | 0 | `None` |
| `kv_indices` 有效部分 | `None` | 1～5 | 1～6 | 1～7 | `None` |
| `kv_allocated_len` | 0 | 5 | 6 | 7 | 0 |
| `finished_reason` | `None` | `None` | `None` | `None` | `length` |

- **KV 在 forward 前分配，token 在 forward 后追加**。所以每步跑完时，`output_ids` 总比已有的 KV 多出最新的 1 个。
- 最后的 576 没有喂回模型，所以一共 8 个 token，只用了 7 个 slot。
- 结束后，7 个 slot 都交给了 prefix cache，没有还给空闲列表。

### 请求 B：同样的 prompt，命中缓存

| 步 | 类型 | `input_ids` | `positions` | `out_cache_loc` | 采样得到 |
|---|---|---|---|---|---|
| 1 | prefill | **374** | 4 | 8 | 12095 |
| 2 | decode | 12095 | 5 | 9 | 13 |
| 3 | decode | 13 | 6 | 10 | 576 |

| 字段 | A 第 1 步 | B 第 1 步 |
|---|---|---|
| `prefix_indices` | `[]` | `[1, 2, 3, 4]`，直接用 A 留下的 KV |
| `extend_input_len` | 5 | **1** |
| `kv_indices` 有效部分 | 1, 2, 3, 4, 5 | **1, 2, 3, 4**, 8 |
| `cache_protected_len` | 0 | 4，这 4 个归树，B 不能释放 |

- A 留下的 7 个里包含 B 的全部 5 个，但最后 1 个必须重算：缓存里只有 KV，没有 logits，不算就没法采样。
- B 结束时，树里已经有同样的 7 个 token，所以 B 自己的 8、9、10 是重复的，还给空闲列表。树还是 7 个 slot。

## 3. `Req` 的一生

| 阶段 | 在哪 | 发生什么 | 修改的字段 |
|---|---|---|---|
| 创建 | `add_request` | 检查长度和 KV 总需求，进 `waiting_queue` | `rid`、`origin_input_ids`、`sampling_params`、`eos_token_ids` |
| 查缓存 | `init_next_round_input` | 找最长的已缓存前缀 | `fill_ids`、`prefix_indices`、`last_node`、`cache_protected_len`、`extend_input_len` |
| 准入 | `PrefillAdder.add_one_req` | 预留 KV，锁住前缀；要分块就改小计算量 | `extend_input_len` |
| 分配 | `alloc_for_extend` | 拿到一行和新的 slot | `req_pool_idx`、`kv_indices`、`kv_allocated_len` |
| 算完一块（分块时） | `checkpoint` | 算好的部分交给树，下一步由 `add_chunked_req` 接着算 | `cache_protected_len`、`last_node`、`kv_indices` |
| 每步 decode | `alloc_for_decode` | 多分配 1 个 slot | `kv_indices`、`kv_allocated_len` |
| 每得到 1 个 token | `process_batch_result` | 追加，检查是否结束 | `output_ids`、`finished_reason` |
| 结束 | `release_kv_cache` | KV 交给树，解锁，归还行 | `fill_ids` 先补全，KV 字段再由 `reset_kv` 清空 |

`Req` 里的 `lock` 和 `is_chunked` 目前没有用到，读代码时可以跳过。

### 怎么判断结束

`Req.check_finished` 在每次追加 token 后按顺序检查：

| 顺序 | 条件 | `finished_reason` |
|---|---|---|
| 1 | `len(output_ids) >= max_new_tokens` | `length` |
| 2 | 最新的 token 在 `stop_token_ids` 里 | `stop` |
| 3 | 最新的 token 是 EOS，并且没开 `ignore_eos` | `stop` |
| 取消 | 由 `abort` 设置，不经过这里 | `abort` |

`max_new_tokens` 在 `add_request` 里可能已经被改小，保证 prompt 加输出不超过上下文长度。

### 三个容易混的 token 列表

| | 内容 | 什么时候变 |
|---|---|---|
| `origin_input_ids` | prompt | 从不改变 |
| `output_ids` | 已生成的 token | 每步加 1 个 |
| `fill_ids` | 前两个拼起来的**快照** | 只在查缓存和结束时更新，decode 时不变 |

要知道现在一共多少 token，用 `seqlen`，不要用 `len(fill_ids)`。KV 字段的细节见 [kv_cache.md](kv_cache.md) 第 1 节。

## 4. `Req`、`ScheduleBatch`、`ForwardBatch`

```text
Req          一个请求的全部状态                  Python 对象，活到请求结束
  │ 多个放在一起
  ▼
ScheduleBatch  这一步跑哪些请求                  prepare_for_extend / prepare_for_decode 拼出 tensor
  │ ForwardBatch.init_new
  ▼
ForwardBatch   模型需要的 tensor                 只活一步，模型和 attention 后端只看它
```

| | `ScheduleBatch` | `ForwardBatch` |
|---|---|---|
| 属于 | 调度 | 模型执行 |
| 知道 `Req` 吗 | 知道，`reqs` 就是列表 | 不知道，只有 tensor 和数字 |
| 活多久 | `running_batch` 一直在，`new_batch` 只活一步 | 一步 |
| 多出来的 | `filter_batch`、`merge_batch` | `positions`、KV pool、attention 后端 |

这样分开，模型代码不用关心调度，调度也可以用假的模型在 CPU 上测试。

两个请求一起 prefill 时，token 首尾相接，不补齐。例如 A 有 3 个新 token，B 有 2 个：

```text
input_ids = [a0, a1, a2, b0, b1]      extend_lens = [3, 2]
```

decode 时每个请求固定 1 个 token，所以 `input_ids` 的长度就是请求数。形状固定，这是 CUDA graph 只用于 decode 的主要原因，见 [execution.md](execution.md) 第 1 节。

## 5. 代码在哪

| 目录 / 文件 | 做什么 | 笔记 |
|---|---|---|
| `entrypoints/` | HTTP 服务、离线 `Engine`，文字和 token 互转 | 本篇 |
| `engine_protocol.py` | 引擎的接口：`GenerateRequest`、`StepOutput`、`step()` | 本篇 |
| `managers/schedule_batch.py` | `Req`、`ScheduleBatch` | 本篇，[scheduler.md](scheduler.md) |
| `managers/scheduler.py`、`schedule_policy.py` | 每步选谁跑 | [scheduler.md](scheduler.md) |
| `mem_cache/` | KV pool、allocator、prefix cache | [kv_cache.md](kv_cache.md)、[radix_cache.md](radix_cache.md) |
| `model_executor/` | `ForwardBatch`、`ModelRunner`、CUDA graph | [execution.md](execution.md) |
| `layers/`、`models/` | 模型的各层，attention 后端 | [execution.md](execution.md) |
| `sampling/` | 采样参数 | |

路径都在 `python/zsgl/` 下面。
