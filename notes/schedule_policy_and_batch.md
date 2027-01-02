# 调度：`schedule_policy.py` 和 `schedule_batch.py` 各管什么

对应代码：`python/zsgl/managers/schedule_policy.py`、`schedule_batch.py`，由 `scheduler.py` 串起来。

相关笔记：字段含义见 [req_kv_fields.md](req_kv_fields.md)，准入时的加锁见 [prefix_lock_and_admission.md](prefix_lock_and_admission.md)。

## 结论

- `schedule_policy.py` 管 **waiting → prefill**：谁先来（`SchedulePolicy`），放不放得下（`PrefillAdder`）。已经在 decode 的请求，它只用来算预留，不会去动。
- `schedule_batch.py` 管 **一批请求怎么变成一次 forward 的输入**：分配 KV、拼 tensor、过滤、合并。
- 本项目**没有抢占**：准入时全额预留 KV（`new_token_ratio = 1.0`），所以 decode 不会中途缺 KV。
- SGLang **有抢占**。只要把 `new_token_ratio` 调到 1 以下，就必须同时实现它，见第 5 节。

## 1. 一个请求经过哪些代码

```text
add_request                         进入 waiting_queue
  │
get_new_batch_prefill
  ├─ SchedulePolicy.calc_priority   排序                        schedule_policy
  ├─ Req.init_next_round_input      查缓存，得到 extend_input_len  schedule_batch
  ├─ PrefillAdder.add_one_req       准入：检查额度、加锁、记账       schedule_policy
  └─ ScheduleBatch.prepare_for_extend  真正分配 KV、拼 tensor     schedule_batch
  │
forward → process_batch_result      第一个输出 token 来自 prefill
  │
get_next_batch_to_run
  ├─ filter_batch / merge_batch     并入 running_batch           schedule_batch
  └─ prepare_for_decode             每步每个请求 1 个新 slot       schedule_batch
  │
结束 → release_kv_cache
```

## 2. `SchedulePolicy`：谁先来

| 策略 | 顺序 | 备注 |
|---|---|---|
| `fcfs` | 到达顺序 | `add_request` 只 append，队列本来就有序，直接 `return` |
| `lpm` | 命中前缀从长到短，要 `reverse=True` | 先对每个请求 `init_next_round_input`，再排 |

- 不要按 `rid` 排：HTTP 请求的 `rid` 是 uuid，和到达顺序无关。
- `lpm` 看命中长度 `len(prefix_indices)`，不是剩余计算量 `extend_input_len`。
- 要原地 `.sort()`，`sorted()` 改不到外面的队列。

## 3. `PrefillAdder`：放不放得下

每次组 prefill batch 都新建一个，用完就丢。

| 额度 | 限制什么 | 初始值 |
|---|---|---|
| `rem_input_tokens` | 这一步的**计算量** | `max_prefill_tokens`，每次重置 |
| `rem_total_tokens` | **KV** | 空闲 + 可驱逐 - `reserved_tokens` |
| `rem_chunk_tokens` | 这一步所有请求合计的计算量，超出就切块（S6） | `chunked_prefill_size`，每次重置；`None` 表示不切 |

`reserved_tokens` 是已经承诺、但还没分配的 KV。要自己记，因为准入时 `available_size()` 不会变。

三个地方会加它。前两个的起点和是否减 1 都不同：

| | `__init__`：运行中的请求 | `add_one_req`：新请求 |
|---|---|---|
| 起点 | `kv_allocated_len` | `len(prefix_indices)` |
| 终点 | 起点 + `rem` | 起点 + `extend_input_len` + `rem - 1` |
| 为什么 | `kv_allocated_len` 已经少算最新的那个输出 | 最后一个输出不喂回模型，不占 KV，要自己减 |

第三个是 `add_chunked_req`：没算完的请求不在 `running_batch` 里，所以每步要重新预留它剩下的 prompt 和输出，起点是 `kv_allocated_len`，同样减 1。

`rem = max_new_tokens - len(output_ids)`。终点里的输出部分要乘 `new_token_ratio` 再取 `int`；起点和终点各自按页取整后再相减。

例子：prompt 100，最多输出 50，没命中缓存，`page_size=1`。两种算法的终点都是 149：

| 时刻 | 起点 | `rem` | 终点 |
|---|---|---|---|
| 准入时 | 0 | 50 | 0 + 100 + 49 = 149 |
| prefill 后（输出 1 个） | 100 | 49 | 100 + 49 = 149 |
| 输出 20 个后 | 119 | 30 | 119 + 30 = 149 |

### 第一个请求可以超出 `max_prefill_tokens`

没开 chunk 时，`add_one_req` 的预算检查是：

```python
if self.can_run_list and chunk_len > self.rem_input_tokens:
    return AddReqResult.NO_TOKEN
```

**两边都成立才拒绝**。`can_run_list` 为空，说明它是这一步的第一个请求，超了也放行。

例子：`max_prefill_tokens=100`，A=30，B=1000。

| 步 | 请求 | `can_run_list` | 超预算 | 结果 |
|---|---|---|---|---|
| 1 | A | 空 | 否 | 准入，剩 70 |
| 1 | B | `[A]` | 是 | 拒绝，等下一步 |
| 2 | B | 空 | 是 | **破例准入**，剩 -900，这一步只跑 B |

- 为什么要破例：不切块时 B 每一步都超，不破例就永远跑不了，`fcfs` 下还会堵住后面所有请求。
- 为什么可以破例：`max_prefill_tokens` 只是为了控制每步的耗时和显存，不是硬限制。代价是这一步更慢，临时显存更高。
- 破例的**只有 prefill 预算**。`max_running_requests` 和 KV（`need > rem_total_tokens`）对第一个请求照样检查。总需求超过整个 KV pool 的请求永远放不下，`add_request` 会直接报错，不让它排队。
- 开了 chunk 就不破例：超出的部分切开，留到后面的步骤算，见 [batch_flow.md](batch_flow.md) 第 8 节。

## 4. `ScheduleBatch`：变成一次 forward

| 方法 | 做什么 |
|---|---|
| `prepare_for_extend` | 分配 row 和 KV，每个请求取 `fill_ids[prefix : prefix + extend]` 拼起来 |
| `prepare_for_decode` | 每个请求分配 1 个 slot，输入是 `output_ids[-1]` |
| `filter_batch` | 去掉已结束的请求，或只留 `keep_indices` |
| `merge_batch` | 把刚 prefill 完的请求并进 `running_batch` |

- `filter_batch` 和 `merge_batch` 只改 `reqs`，tensor 由下一次 `prepare_for_*` 重建。
- KV 在 forward **之前**分配，`output_ids` 在 forward **之后**追加。
- 请求结束分两步：先在 `process_batch_result` 里释放 KV，下一步才被 `filter_batch` 移出。中间这段时间 `running_batch` 里会有 KV 已释放的请求，所以 `PrefillAdder.__init__` 要跳过 `finished()`。

### 每一步产生几个 token

每跑一步，**这个 batch 里的每个请求正好产生 1 个 token**，prefill 和 decode 都一样：

| 这一步 | 输入 | 产生 |
|---|---|---|
| prefill（EXTEND） | prompt 里没命中缓存的部分，多长都行 | 第 1 个输出，由最后一个位置的 logits 采样 |
| decode（DECODE） | 上一个输出 token | 下一个输出 |

- 输出 N 个 token = **1 次 prefill + (N - 1) 次 decode**。`max_new_tokens=6` 就是 1 + 5。
- 一个 batch 只会是其中一种，不会混着。但两种都会走 `process_batch_result`，所以那里不用区分，每个请求都是追加 1 个 token。
- 请求可能在 prefill 这一步就结束：`max_new_tokens=1`，或者第一个 token 就是结束符。
- 不在 batch 里的请求这一步没有新 token。例如 A 在 decode，B 刚到，这一步只 prefill B，A 停一步。
- 例外（S6 分块）：中间的 chunk 也会采样，但那个 token 没有意义，要跳过；最后一块算完才有第 1 个输出。

`process_batch_result` 里的顺序不能换：追加 token → `check_finished` → `stream_output` → 已结束的先更新 `fill_ids`，再 `release_kv_cache`。

`fill_ids` 在 decode 时不会自动变长，而释放时要用它把 KV 存进 prefix cache。`ChunkCache` 什么都不存，漏了更新也测不出来。

## 5. decode 到一半会被抢占吗

### 本项目：不会

准入时已经为每个请求留够了跑到 `max_new_tokens` 的 KV，放不下就继续等。mini-sglang 也是这样。代价是并发低：用户设了 4096 却只输出 200 个，多留的部分一直空着。

### SGLang：有两种

| | retract | priority preemption |
|---|---|---|
| 触发 | 下一步 decode 的 KV 不够 | 高优先级请求进不来 |
| 在哪 | `Scheduler.update_running_batch` → `ScheduleBatch.retract_decode` | `PrefillAdder.preempt_to_schedule` |
| 踢谁 | 默认是输出最少的；一样多时先踢 prompt 最长的 | 优先级低、且差值超过阈值的 |

也就是说，因为缺 KV 而抢占发生在 **decode 一侧**（`schedule_batch.py`），不在 `PrefillAdder` 里；只有按优先级抢占才在 `schedule_policy.py`。

retract 之后，请求回到 `waiting_queue`，`output_ids` 保留。一般情况下，再次准入时把 `prompt + output_ids` 当输入重新 prefill，已生成的 token 不会丢，代价是重算 KV。

`new_token_ratio` 是它的调节阀：没有 retract 时逐步衰减，准入更激进；发生 retract 后按实际输出情况重新估算。

### 如果以后要在本项目里加 retract

已经支持的：

- `init_next_round_input` 用的是 `origin_input_ids + output_ids`，恢复时会带上已生成的 token。
- `add_one_req` 的 `rem` 减去了 `len(output_ids)`，不会重复预留。
- `stream_output` 按已发送的数量截取，恢复后不会重复输出。

需要新加或修改的：

1. `update_running_batch`：`prepare_for_decode` 之前检查 KV 够不够，不够就选请求踢掉，至少保留一个。
2. 释放用 `release_kv_cache(checkpoint=False)`，马上腾出空间。
3. 用 `filter_batch(keep_indices=...)` 移出。默认的 `filter_batch()` 只去掉已结束的，被踢的请求并没有结束。
4. `fcfs` 不能再直接 `return`：被踢的请求 append 到队尾，顺序就乱了。要给 `Req` 加递增的到达序号，按它从小到大排。
5. `new_token_ratio` 动态调整，否则可能反复"准入 → 踢掉"。
