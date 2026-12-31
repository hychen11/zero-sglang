# KV slot 的一生：现在归谁，由谁释放

对应代码：`python/zsgl/mem_cache/common.py`（`alloc_for_extend`、`release_kv_cache`），`python/zsgl/mem_cache/radix_cache.py`（`insert`、`checkpoint`、`evict`）。

`kv_indices`、`cache_protected_len` 等字段的含义见 [req_kv_fields.md](req_kv_fields.md)，加锁见 [prefix_lock_and_admission.md](prefix_lock_and_admission.md)。

## 结论

- 任何时刻，一个 slot 只有**一个主人**：空闲（allocator）、请求、树。
- `insert` 不释放 slot，只是把它从请求**转给树**，KV 留在显存里等着复用。
- 归树的只能由 `evict` 释放；归请求的由 `checkpoint` / `release_kv_cache` 释放。分界线是 `cache_protected_len`。

## 1. 状态变化

```text
空闲 ──alloc──> 请求 ──insert──> 树 ──evict──> 空闲
                 └────free（重复 / 零头 / abort）────> 空闲
```

请求 A 的 token 是 `[1,2,3,4]`，分到 slot 10~13（`page_size=1`，为了简单忽略输出）：

| 步骤 | 发生什么 | 10~13 归谁 |
|---|---|---|
| 查 | `match_prefix` 没命中 | 空闲 |
| 分配 | `alloc_for_extend` | 请求 A |
| 计算 | 模型把 KV 写进去 | 请求 A |
| 存 | A 结束，`release_kv_cache` → `checkpoint` → `insert` | 树 |
| 复用 | 请求 B 命中，加锁后直接用 | 树（B 只是借用） |
| 驱逐 | 空闲 slot 不够，且没有请求锁着它 | 空闲 |

显存够用时不会驱逐，缓存一直留着。

## 2. 什么时候释放

| 情况 | 释放哪些 | 谁来释放 |
|---|---|---|
| 树里已经有同样的前缀 | `kv_indices[cache_protected_len : prefix_len]` | `checkpoint` |
| 不满一页的零头，进不了树 | `kv_indices[cache_protected_len : kv_allocated_len]` | `release_kv_cache` |
| 请求被 abort，不存进树 | 同上 | `release_kv_cache(checkpoint=False)` |
| 空闲 slot 不够 | 最久没用、没加锁的叶子 | `evict` |

第二行的 `cache_protected_len` 是 `checkpoint` 更新**之后**的值，所以只剩零头。

## 3. 重复的 slot

树里已有 `[1,2,3,4]`（slot 10~13），现在插入 `[1,2,3,4,5,6]`，`insert` 返回 `prefix_len=4`，只存 `[5,6]`。前 4 个要不要释放，取决于请求手里是哪几个 slot：

| | 请求的 slot | `cache_protected_len` | 释放 `[cache_protected_len : 4]` |
|---|---|---|---|
| 开始时命中了 | `[10,11,12,13, 24,25]` | 4 | 空的，什么都不释放 |
| 开始时没命中，自己又算了一份 | `[20,21,22,23, 24,25]` | 0 | 20~23 |

第二种出现在两个相同开头的请求几乎同时开始：B 查的时候 A 还没存进树。两份 KV 内容相同，留一份就行。

释放 20~23 之后，`checkpoint` 还要重新 `match_prefix`，把请求那一行的 20~23 改成 10~13，否则请求继续运行时会读到已经释放的 slot。

`insert` 自己不能释放，因为只看参数分不清是上面哪一种，只能用 `prefix_len` 告诉调用方。

## 4. 容易写错的地方

- 从 0 开始释放，而不是从 `cache_protected_len`：命中的情况下，会把树的 10~13 释放掉，别的请求就可能覆盖它们。
- 忽略 `prefix_len`：20~23 没有主人，泄漏。不会报错，只是可用的 KV 越来越少，空闲时 `check_memory()` 能查出来。
- `insert` 存 `value` 时不 `.clone()`：`kv_indices` 是 `req_to_token` 那一行的 view，这一行分给别的请求后，树里的 slot 号会跟着变。
- `insert` 之后马上释放全部 slot：树还指着它们，下次命中读到的是别人的 KV。
