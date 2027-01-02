# `new_batch` 和 `running_batch`：请求怎么在 batch 之间流动

对应代码：`python/zsgl/managers/scheduler.py` 的 `get_next_batch_to_run`、`get_new_batch_prefill`。

相关笔记：一步的完整流程见 [scheduler_loop.md](scheduler_loop.md)，准入见 [schedule_policy_and_batch.md](schedule_policy_and_batch.md)，为什么只有一个 `chunked_req` 见 [single_chunked_req.md](single_chunked_req.md)。

## 结论

- `new_batch` 全是 **prefill**，`running_batch` 是 **decode** 的。每步只跑其中一个，有 `new_batch` 就先跑它。
- `new_batch` 里可以混"chunked 的下一块"和"新请求"，两者都是 prefill，不会混进 decode。
- prompt 没算完的请求不进 `running_batch`，由 `self.chunked_req` 记着。

## 1. 请求存放的地方

| 名字 | 里面是谁 | 阶段 | 活多久 |
|---|---|---|---|
| `waiting_queue` | 新来的，一个 token 都没算 | 还没开始 | 长期 |
| `self.chunked_req` | prompt 算了一部分的，最多 1 个 | prefill 中 | 直到算完 |
| `running_batch` | prompt 已算完，或这一步就算完的 | decode | 长期 |
| `new_batch` | 这一步要 prefill 的 | prefill | 只有这一步 |

前三个是请求"住"的地方，`new_batch` 是每步临时拼出来的。

## 2. 流动路线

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

## 3. 每步怎么选

1. 拼 `new_batch`：`chunked_req` 优先用预算，剩下的给 `waiting_queue`。
2. 拼出来了：这一步跑 `new_batch`，`running_batch` 里的老请求停一步。
3. 拼不出来：这一步跑 `running_batch`，每个请求 decode 1 个 token。

## 4. 完整例子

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

## 5. 登记到 `running_batch`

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

## 6. `filter_batch` 去掉谁

去掉**已结束的**和 `chunked_req_to_exclude`，留下其余的。它直接修改 `self.reqs`，**没有返回值**。

请求结束或 abort 时只释放 KV，不会从 `running_batch` 里移走，所以要在用它之前清理。一共三处：

| 在哪 | 主要去掉谁 | 为什么 |
|---|---|---|
| `get_new_batch_prefill` | 已结束的 | 它们还占着 `max_running_requests` 的名额，新请求会白等一步 |
| `update_running_batch` | 已结束的 | 它们的 KV 已释放，不能再 decode |
| `get_next_batch_to_run` | 没算完的 `chunked_req` | 还不能 decode |

前两处都要有：没有等待的和 chunked 的请求时，`get_new_batch_prefill` 一开头就返回了，走不到它的 `filter_batch`。

## 7. 从队列里移出几个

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
