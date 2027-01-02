# 准入时为什么"查一次，加锁，再查一次"

对应代码：`python/zsgl/managers/schedule_policy.py::PrefillAdder.add_one_req`。

`prefix_indices`、`kv_allocated_len` 等字段的含义见 [req_kv_fields.md](req_kv_fields.md)。

## 结论

- `inc_lock_ref` 之后，`rem_total_tokens` **可能变小**：命中的前缀不能再驱逐，从 `evictable_size()` 里去掉了。
- 保证正确的是**加锁后的第二次检查**。加锁前的那次只是提前退出，省掉一次加锁和解锁。
- 第二次检查不通过，必须 `dec_lock_ref`，否则这段前缀永远不能驱逐。

## 1. 可用 KV 怎么算

```text
rem_total_tokens = available_size() + evictable_size() - reserved_tokens
                   空闲               可驱逐              已承诺、还没分配
inc_lock_ref 后：    不变               可能变小            不变
```

它写成 property，所以第二次读会重新计算，拿到加锁后的值。`rem_input_tokens` 只管计算量，不受加锁影响。

## 2. 一个例子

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

## 3. 什么时候会变

| 情况 | `inc_lock_ref` 后 `rem_total_tokens` |
|---|---|
| 命中的前缀没有别人锁着 | 减少命中的长度 |
| 前缀已经被别的请求锁着 | 不变，它本来就不算可驱逐 |
| 没命中，或使用 `ChunkCache` | 不变 |

所以用 `ChunkCache` 时漏写第二次检查，测试也发现不了，换成 `RadixCache` 才会出问题。

## 4. 锁的生命周期

| 时刻 | 锁 |
|---|---|
| `init_next_round_input` | 只查询，设置 `last_node`，**不加锁** |
| `add_one_req` 准入 | `inc_lock_ref(req.last_node)`，锁一直保留 |
| `add_one_req` 第二次检查不通过 | `dec_lock_ref(req.last_node)` |
| `checkpoint` | 换锁：解开旧节点，锁住新的最深节点 |
| `add_chunked_req`（S6） | 不再加锁，一直持有之前的锁 |
| 请求结束或 abort | `release_kv_cache` 里 `dec_lock_ref` |

## 5. 容易写错的地方

- 准入后要 `reserved_tokens += need`。这时 KV 还没真正分配，`available_size()` 不变，不记账的话，下一个请求会把同一份 KV 再算一遍。
- 等待中的请求 `last_node` 可能不是 `None`，但它没有持锁。abort 它时不能走 `release_kv_cache`，否则会多解一次锁。
