# 调度：从请求到达到结束

对应代码：`python/zsgl/managers/scheduler.py`、`schedule_policy.py`、`schedule_batch.py`。

相关笔记：`kv_indices`、`extend_input_len` 等字段见 [kv_cache.md](kv_cache.md) 第 1 节，prefix cache 见 [radix_cache.md](radix_cache.md)。

## 结论

- 每次 `step()` 只跑**一种** batch：有请求能 prefill 就 prefill，否则 decode。这就是"prefill 优先"。
- `new_batch` 全是 prefill，`running_batch` 是 decode 的。prompt 没算完的请求不进 `running_batch`，由 `self.chunked_req` 记着，最多一个。
- 准入时全额预留 KV（`new_token_ratio = 1.0`），所以 decode 不会中途缺 KV，本项目**没有抢占**。
- 每个请求的 KV **恰好释放一次**：正常结束在 `process_batch_result`，取消在 `abort`。

三个文件的分工：

| 文件 | 管什么 | 见 |
|---|---|---|
| `scheduler.py` | 主流程，串起下面两个 | 第 1、2、7、8 节 |
| `schedule_policy.py` | waiting → prefill：谁先来，放不放得下 | 第 3～5 节 |
| `schedule_batch.py` | 一批请求怎么变成一次 forward 的输入 | 第 6 节 |

## 1. 一步 `step()`

```text
step()
  ├─ get_next_batch_to_run()
  │    ├─ get_new_batch_prefill()            有请求能进 → 返回 prefill batch
  │    │    ├─ running_batch.filter_batch()     去掉已结束的，空出名额
  │    │    ├─ SchedulePolicy.calc_priority     排序
  │    │    ├─ PrefillAdder.add_chunked_req     先接着算没算完的
  │    │    ├─ Req.init_next_round_input        查缓存，得到 extend_input_len
  │    │    ├─ PrefillAdder.add_one_req         准入：检查额度、加锁、记账
  │    │    └─ prepare_for_extend               真正分配 KV、拼 tensor
  │    └─ update_running_batch()             没有 → 返回 decode batch，或 None
  │         ├─ filter_batch                     去掉已结束的
  │         └─ prepare_for_decode               每个请求 1 个新 slot
  ├─ run_batch()                             forward + 采样，每个请求 1 个 token
  └─ process_batch_result()                  追加 token、判断结束、发送、释放 KV
```

- 准入时遇到第一个放不下的就停，所以准入的一定是队列最前面连续的几个。
- `get_next_batch_to_run` 组好了 `new_batch` 就返回它，不是返回 `running_batch`。

## 2. 请求怎么在 batch 之间流动

### 存放的地方

| 名字 | 里面是谁 | 阶段 | 活多久 |
|---|---|---|---|
| `waiting_queue` | 新来的，一个 token 都没算 | 还没开始 | 长期 |
| `self.chunked_req` | prompt 算了一部分的，最多 1 个 | prefill 中 | 直到算完或 abort |
| `running_batch` | prompt 已算完，或这一步就算完的 | decode | 长期 |
| `new_batch` | 这一步要 prefill 的 | prefill | 只有这一步 |

前三个是请求"住"的地方，`new_batch` 是每步临时拼出来的。它可以混着放"chunked 的下一块"和"新请求"，两者都是 prefill；`chunked_req` 优先用预算，剩下的给 `waiting_queue`。

### 流动路线

```text
add_request
    ↓
waiting_queue ──add_one_req──┐
                             ├→ new_batch ─ forward ─┬─ 算完 → running_batch → decode → 结束
chunked_req ─add_chunked_req─┘                       │
    ↑                                                │
    └──────────────── 没算完 ────────────────────────┘
```

每个请求的第一块走 `add_one_req`，后面的块走 `add_chunked_req`。

### 完整例子

`chunked_prefill_size=10`，`page_size=1`。Y 已经在 decode；第 1 步来了 A（4 个 token）和 C（25），第 2 步来了 B（3）。

| 步 | 这步跑什么 | 类型 | `chunked_req` | `running_batch` | 谁有新 token |
|---|---|---|---|---|---|
| 1 | A 算 4，C 算 6 | prefill | C（6/25） | Y, A | A |
| 2 | C 算 10 | prefill | C（16/25） | Y, A | 无 |
| 3 | C 算 9，B 算 1 | prefill | B（1/3） | Y, A, C | C |
| 4 | B 算 2 | prefill | `None` | Y, A, C, B | B |
| 5 | 4 个请求各算 1 个 | decode | `None` | Y, A, C, B | 全部 |

- 第 2 步：C 用光了预算，B 留在 `waiting_queue`。
- 第 3 步：C 算完还剩 1 个预算，B 被切成 1，接替 C 成为新的 `chunked_req`。
- 第 1–4 步：Y 一直停着。这是 prefill 优先的代价；SGLang 可选的 mixed chunk 会把 decode 和 chunk 放进同一个 batch，本项目没做。
- prompt 算完的**那一步**就产生第一个 token，不用等到 decode。

### 登记到 `running_batch`

```python
self.running_batch.merge_batch(new_batch)
self.running_batch.filter_batch(chunked_req_to_exclude=self.chunked_req)
return new_batch
```

先全部登记，再把没算完的那个划掉。以第 1 步为例：

```text
new_batch               = [A, C]       C 没算完
merge 后 running_batch  = [Y, A, C]
filter 后 running_batch = [Y, A]
返回 new_batch          = [A, C]       这一步照样计算 C 的这一块
```

- 过滤的是 `running_batch`，不是 `new_batch`，否则 C 的这一块就没人算了。
- A 会同时出现在两边，但这一步只跑 `new_batch`，A 从下一次 decode 步开始才 decode。
- 算最后一块时 `self.chunked_req` 已经不是 C，C 就正常留下。
- 不划掉的话，C 每算一块就多登记一次，还会没算完 prompt 就去 decode。

这样可行，是因为 `merge_batch` 和 `filter_batch` 只改 `reqs`，tensor 要到下一次 `prepare_for_decode` 才重建，那时 prefill 已经跑完。

SGLang 是等 prefill 跑完，**下一步开头**再把 `last_batch` 并进来，效果一样：

```python
last = self.last_batch
if last is not None and last.forward_mode == ForwardMode.EXTEND:
    last.filter_batch(chunked_req_to_exclude=self.chunked_req)
    self.running_batch.merge_batch(last)
```

这种写法要判断 `EXTEND`，因为上一步是 decode 时，`last_batch` 就是 `running_batch` 自己，再并一次就重复了。

### `filter_batch` 去掉谁

去掉**已结束的**和 `chunked_req_to_exclude`，留下其余的。它直接修改 `self.reqs`，**没有返回值**。

请求结束或 abort 时只释放 KV，不会从 `running_batch` 里移走，所以要在用它之前清理。一共三处：

| 在哪 | 主要去掉谁 | 为什么 |
|---|---|---|
| `get_new_batch_prefill` | 已结束的 | 它们还占着 `max_running_requests` 的名额，新请求会白等一步 |
| `update_running_batch` | 已结束的 | 它们的 KV 已释放，不能再 decode |
| `get_next_batch_to_run` | 没算完的 `chunked_req` | 还不能 decode |

前两处都要有：没有等待的和 chunked 的请求时，`get_new_batch_prefill` 一开头就返回了，走不到它的 `filter_batch`。

### 从队列里移出几个

`can_run_list` 里可能有 `chunked_req`，它早就不在 `waiting_queue` 里，切片时要减掉：

```python
self.waiting_queue = self.waiting_queue[len(adder.can_run_list) - num_chunked :]
```

| `can_run_list` | `num_chunked` | 从队列移出 |
|---|---|---|
| `[A, B]`，都是新请求 | 0 | 2 |
| `[C, A]`，C 是接着算的 | 1 | 1 |
| `[C]` | 1 | 0 |

不减会多移出一个还没跑的请求，它就永远不会被执行。`num_chunked` 要在调用 `add_chunked_req` 时记下，之后 `self.chunked_req` 可能已经变成 `None`。

## 3. `SchedulePolicy`：谁先来

| 策略 | 顺序 | 备注 |
|---|---|---|
| `fcfs` | 到达顺序 | `add_request` 只 append，队列本来就有序，直接 `return` |
| `lpm` | 命中前缀从长到短，要 `reverse=True` | 先对每个请求 `init_next_round_input`，再排 |

- 不要按 `rid` 排：HTTP 请求的 `rid` 是 uuid，和到达顺序无关。
- `lpm` 看命中长度 `len(prefix_indices)`，不是剩余计算量 `extend_input_len`。
- 要原地 `.sort()`，`sorted()` 改不到外面的队列。

## 4. `PrefillAdder`：放不放得下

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
- 开了 chunk 就不破例：超出的部分切开，留到后面的步骤算，见第 5 节。

### 为什么"查一次，加锁，再查一次"

- `inc_lock_ref` 之后，`rem_total_tokens` **可能变小**：命中的前缀不能再驱逐，从 `evictable_size()` 里去掉了。
- 保证正确的是**加锁后的第二次检查**。加锁前的那次只是提前退出，省掉一次加锁和解锁。
- 第二次检查不通过，必须 `dec_lock_ref`，否则这段前缀永远不能驱逐。

#### 可用 KV 怎么算

```text
rem_total_tokens = available_size() + evictable_size() - reserved_tokens
                   空闲               可驱逐              已承诺、还没分配
inc_lock_ref 后：    不变               可能变小            不变
```

它写成 property，所以第二次读会重新计算，拿到加锁后的值。`rem_input_tokens` 只管计算量，不受加锁影响。

#### 例子

prompt 有 120 个 token，命中 100，最多输出 50，`page_size=1`：

```text
need = 20（没命中的 prompt）+ 49（输出，最后一个不占 KV）= 69
```

此时空闲 10，可驱逐 100，而且可驱逐的正好就是它命中的那 100 个：

| | 空闲 | 可驱逐 | `rem_total_tokens` | 69 够吗 |
|---|---|---|---|---|
| 加锁前 | 10 | 100 | 110 | 看起来够 |
| 加锁后 | 10 | 0 | 10 | 不够 |

加锁前的 110 里，有 100 个是它自己要复用的前缀，不能靠驱逐它们来腾位置。只查第一次就会误准入，等到 `alloc_for_extend` 才报 `out of KV slots`。

#### 什么时候会变

| 情况 | `inc_lock_ref` 后 `rem_total_tokens` |
|---|---|
| 命中的前缀没有别人锁着 | 减少命中的长度 |
| 前缀已经被别的请求锁着 | 不变，它本来就不算可驱逐 |
| 没命中，或使用 `ChunkCache` | 不变 |

所以用 `ChunkCache` 时漏写第二次检查，测试也发现不了，换成 `RadixCache` 才会出问题。

#### 锁的生命周期

| 时刻 | 锁 |
|---|---|
| `init_next_round_input` | 只查询，设置 `last_node`，**不加锁** |
| `add_one_req` 准入 | `inc_lock_ref(req.last_node)`，锁一直保留 |
| `add_one_req` 第二次检查不通过 | `dec_lock_ref(req.last_node)` |
| `checkpoint` | 换锁：解开旧节点，锁住新的最深节点 |
| `add_chunked_req`（S6） | 不再加锁，一直持有之前的锁 |
| 请求结束或 abort | `release_kv_cache` 里 `dec_lock_ref` |

## 5. 分块：为什么同一时间只有一个没算完的请求

- `chunked_prefill_size` 限制的是**一步里所有请求合计**算多少 token，不是每个请求切多大。
- 请求被切，说明这一步的预算不够了，所以一步最多切出一个。
- 没算完的请求下一步**最先**用预算，它算完之前，别人不会被切。所以一个 `chunked_req` 变量就够，不需要列表。

### 一步最多切出一个

`rem_chunk_tokens` 是这一步的剩余预算，每准入一个请求就扣减。例：预算 100，`page_size=1`，A=30、B=50、C=200。

| 步 | 请求 | 这步算 | 剩余预算 | 结果 |
|---|---|---|---|---|
| 1 | A | 30 | 70 | `CONTINUE` |
| 1 | B | 50 | 20 | `CONTINUE` |
| 1 | C | 20 | 0 | 被切，返回 `OTHER`，停止准入 |
| 2 | C | 100 | 0 | 没算完 |
| 3 | C | 80 | 20 | 算完，剩下的 20 可以给别人 |

### 两个变量

| 变量 | 含义 | 活多久 |
|---|---|---|
| `scheduler.chunked_req` | 还没算完的请求 | 跨步，直到算完或 abort |
| `adder.new_chunked_req` | **这一步新切出来**的请求 | 只有这一步，adder 用完就丢 |

请求被准入后就离开了 `waiting_queue`，所以 scheduler 必须自己记住它，否则剩下的部分没人接着算。

### 交接

同一步里，旧的可能算完，新的又被切出来。接上面的第 3 步：C 算完后剩 20，D=200 进来，被切成 20。

```text
add_chunked_req(C)  → 返回 None        scheduler.chunked_req = None
add_one_req(D)      → 返回 OTHER       adder.new_chunked_req = D
这一步结束                              scheduler.chunked_req = D
```

如果 C 没算完，`add_chunked_req` 返回 C，`chunked_req` 不变，这一步也不会切出新的。

### `has_chunked_req` 挡什么

`page_size > 1` 时，切点要对齐到页边界，预算可能剩下不到一页。例：`page_size=4`，预算 10，C 只算 8，剩 2。

- 后面的请求 2 个 token 以内就能算完：可以准入，不用切。
- 放不下、需要切：`has_chunked_req=True`，直接返回 `OTHER`。

按现在的规则，剩余不到一页时，对齐后的长度本来就是 0，也切不出来。所以这个判断是一道保险：把"只有一个"写明确，避免新请求覆盖掉还没算完的 `chunked_req`。

### 只留一个的好处

算到一半的请求占着 KV，却还不能输出 token。同时留很多个，KV 被占住，谁都出不来；集中算完一个，它就能尽早输出第一个 token。

## 6. `ScheduleBatch`：变成一次 forward

| 方法 | 做什么 |
|---|---|
| `prepare_for_extend` | 分配 row 和 KV，每个请求取 `fill_ids[prefix : prefix + extend]` 拼起来 |
| `prepare_for_decode` | 每个请求分配 1 个 slot，输入是 `output_ids[-1]` |
| `filter_batch` | 去掉已结束的请求，或只留 `keep_indices` |
| `merge_batch` | 把刚 prefill 完的请求并进 `running_batch` |

- `filter_batch` 和 `merge_batch` 只改 `reqs`，tensor 由下一次 `prepare_for_*` 重建。
- KV 在 forward **之前**分配，`output_ids` 在 forward **之后**追加。
- 请求结束分两步：先在 `process_batch_result` 里释放 KV，下一步才被 `filter_batch` 移出。中间这段时间 `running_batch` 里会有 KV 已释放的请求，所以 `PrefillAdder.__init__` 要跳过 `finished()`。

## 7. `process_batch_result`：每一步产生几个 token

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

## 8. 取消和泄漏检查

### `abort` 的三种情况

| 请求在哪 | 有 KV 吗 | 怎么做 |
|---|---|---|
| `waiting_queue` | 没有，也没持锁 | 标记 `FINISH_ABORT`，移出队列 |
| `chunked_req`（prompt 没算完） | 有 | 同下，再把 `self.chunked_req` 设为 `None` |
| `running_batch` / `last_batch` | 有 | 标记 `FINISH_ABORT`，`release_kv_cache(checkpoint=False)` |

- 等待中的不能调用 `release_kv_cache`：它的 `last_node` 可能有值，但没有加锁，会多解一次锁。
- 要判断 `not req.finished()`，已结束的 KV 已经还掉了。
- 不用从 batch 里删，下一步 `filter_batch` 会去掉。
- 不产生任何输出，找不到 `rid` 就忽略。

### 怎么发现 KV 泄漏

漏释放时不会报错，输出也正确，只是可用的 KV 越来越少。`check_memory()` 在空闲时检查：

- 空闲 + 缓存里的 KV = 总数
- 没有还锁着的节点
- `req_to_token` 的行全部归还

报 `KV leak` 或 `rows leaked` 时，先查 `process_batch_result` 和 `abort` 有没有漏掉 `release_kv_cache`。

## 9. decode 到一半会被抢占吗

### 本项目：不会

准入时已经为每个请求留够了跑到 `max_new_tokens` 的 KV，放不下就继续等。mini-sglang 也是这样。代价是并发低：用户设了 4096 却只输出 200 个，多留的部分一直空着。

### SGLang：有两种

本项目如果把 `new_token_ratio` 调到 1 以下，预留就不够了，必须同时实现第一种（retract）。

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

## 10. 容易写错的地方

- `update_running_batch` 不先过滤：会给 KV 已释放的请求继续分配 slot。
- 准入后忘了 `reserved_tokens += need`：这时 KV 还没真正分配，`available_size()` 不变，下一个请求会把同一份 KV 再算一遍。
- 第二次检查不通过时忘了 `dec_lock_ref`：这段前缀永远不能驱逐。
- abort 等待中的请求时调用 `release_kv_cache`：它的 `last_node` 可能有值，但没有持锁，会多解一次锁。
- 释放前忘了更新 `fill_ids`，或者漏了第二次检查：用 `ChunkCache` 都测不出来，换成 `RadixCache` 才会出问题。
- `PrefillAdder` 的参数按位置传，漏掉 `max_prefill_tokens` 会让后面的参数错位。
- `rem_total_tokens` 是 property，不加括号。
- `result` 是 `GenerationBatchResult` 对象，token 列表在 `result.next_token_ids`。
