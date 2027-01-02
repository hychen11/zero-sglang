# `Scheduler`：一步 `step()` 里发生了什么

对应代码：`python/zsgl/managers/scheduler.py`。

相关笔记：准入和组 batch 见 [schedule_policy_and_batch.md](schedule_policy_and_batch.md)，加锁见 [prefix_lock_and_admission.md](prefix_lock_and_admission.md)。

## 结论

- 每次 `step()` 只跑**一种** batch：有新请求能进就 prefill，否则 decode。这就是"prefill 优先"。
- 请求结束分两步：`process_batch_result` 释放 KV，下一步的 `filter_batch` 才把它移出 `running_batch`。
- 每个请求的 KV **恰好释放一次**：正常结束在 `process_batch_result`，取消在 `abort`。

## 1. 主流程

```text
step()
  ├─ get_next_batch_to_run()
  │    ├─ get_new_batch_prefill()     有请求能进 → 返回 prefill batch
  │    └─ update_running_batch()      没有 → 返回 decode batch，或 None
  ├─ run_batch()                      forward + 采样，每个请求 1 个 token
  └─ process_batch_result()           追加 token、判断结束、发送、释放 KV
```

例子：A 先到，B 在第 3 步之前到。

| 步 | 跑什么 | 产生 token 的请求 |
|---|---|---|
| 1 | prefill A | A |
| 2 | decode A | A |
| 3 | prefill B | B（A 停一步） |
| 4 | decode A、B | A、B |

## 2. 五个方法

| 方法 | 做什么 | 注意 |
|---|---|---|
| `get_next_batch_to_run` | 先试 prefill，没有再 decode | 返回 `new_batch`，不是 `running_batch` |
| `get_new_batch_prefill` | 过滤、排序、逐个准入、移出队列、分配 KV | 遇到第一个放不下的就停 |
| `update_running_batch` | 过滤、空了返回 `None`、`prepare_for_decode` | 必须先过滤 |
| `process_batch_result` | 追加 token → `check_finished` → `stream_output` → 释放 | 顺序不能换 |
| `abort` | 等待中的移出队列，运行中的释放 KV | 两种情况处理不同 |

- `get_new_batch_prefill` 先 `filter_batch()`，否则已结束的请求还占着 `max_running_requests` 的名额。
- 因为遇到放不下的就停，准入的一定是队列最前面连续的几个，所以可以直接切片：`waiting_queue[len(can_run_list) - num_chunked:]`，要减掉不来自队列的 `chunked_req`。
- `update_running_batch` 如果不先过滤，`prepare_for_decode` 会给 KV 已释放的请求继续分配 slot。

## 3. 新请求什么时候并入 `running_batch`

组好 prefill batch 后**马上**并入，再把没 prefill 完的 `chunked_req` 去掉。这一步只跑新请求：

```python
self.running_batch.merge_batch(new_batch)
self.running_batch.filter_batch(chunked_req_to_exclude=self.chunked_req)
return new_batch
```

它成立，是因为 `merge_batch` 和 `filter_batch` 只改 `reqs`，tensor 要到下一次 `prepare_for_decode` 才重建，那时 prefill 已经跑完。

第二行是 S6 加的。一个 prompt 会分几步 prefill，只并入、不去掉的话有两个问题：

- 每一块都并入一次，同一个请求在 `running_batch` 里重复出现。
- 没 prefill 完、还没有输出 token 的请求，会被当成运行中的拿去 decode。

例子见 [batch_flow.md](batch_flow.md)。

SGLang 是等 prefill 跑完，**下一步开头**再把 `last_batch` 并进来，效果一样：

```python
last = self.last_batch
if last is not None and last.forward_mode == ForwardMode.EXTEND:
    last.filter_batch(chunked_req_to_exclude=self.chunked_req)
    self.running_batch.merge_batch(last)
```

这种写法要判断 `EXTEND`，因为上一步是 decode 时，`last_batch` 就是 `running_batch` 自己，再并一次就重复了。

## 4. `abort` 的两种情况

| 请求在哪 | 有 KV 吗 | 怎么做 |
|---|---|---|
| `waiting_queue` | 没有，也没持锁 | 标记 `FINISH_ABORT`，移出队列 |
| `running_batch` / `last_batch` | 有 | 标记 `FINISH_ABORT`，`release_kv_cache(checkpoint=False)` |

- 等待中的不能调用 `release_kv_cache`：它的 `last_node` 可能有值，但没有加锁，会多解一次锁。
- 要判断 `not req.finished()`，已结束的 KV 已经还掉了。
- 不用从 batch 里删，下一步 `filter_batch` 会去掉。
- 不产生任何输出，找不到 `rid` 就忽略。

## 5. 怎么发现 KV 泄漏

漏释放时不会报错，输出也正确，只是可用的 KV 越来越少。`check_memory()` 在空闲时检查：

- 空闲 + 缓存里的 KV = 总数
- 没有还锁着的节点
- `req_to_token` 的行全部归还

报 `KV leak` 或 `rows leaked` 时，先查 `process_batch_result` 和 `abort` 有没有漏掉 `release_kv_cache`。

## 6. 写的时候踩过的坑

- `result` 是 `GenerationBatchResult` 对象，token 列表在 `result.next_token_ids`。
- `PrefillAdder` 的参数按位置传，漏掉 `max_prefill_tokens` 会让后面的参数错位。
- `rem_total_tokens` 是 property，不加括号。
- 释放前要先更新 `fill_ids`。用 `ChunkCache` 测不出来漏了这一步。
