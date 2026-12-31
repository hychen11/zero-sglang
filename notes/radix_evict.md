# `evict`：从最久没用的叶子开始删

对应代码：`python/zsgl/mem_cache/radix_cache.py` 的 `RadixCache.evict`、`getleaf`、`TreeNode.__lt__`。

slot 归谁、由谁释放，见 [kv_slot_ownership.md](kv_slot_ownership.md)；`child_key` 见 [radix_child_key.md](radix_child_key.md)。

## 结论

- 只删**没加锁的叶子**，最久没用的先删，删够 `num_tokens` 就停。
- 每次删**整个叶子**，所以可能多删；能删的不够时会少删。返回**实际**删的数量，不报错，也不等待。
- 删掉一个节点后，父节点可能变成新的叶子，要在同一次调用里接着考虑它。

## 1. 流程

```text
leaves = 所有没加锁的叶子，heapify

还没删够，并且堆不空？
  ├─ 否 → 返回 evicted
  └─ 是 → heappop 取出最旧的叶子 cur
          1. allocator.free(cur.value)                        slot 还回去
          2. del parent.children[cur.key.child_key(page_size)] 从树上摘掉
          3. _evictable_size -= n，evicted += n                更新计数
          4. 父节点变成没加锁的叶子 → heappush
```

删多少由 `evict_from_tree_cache` 决定，缺多少删多少：`num_tokens - available_size()`。

## 2. 一个例子

要求腾出 3 个，都没加锁：

```text
root ──> A [1,2] ──> B [3]   第 1 秒用过
    │          └───> C [4]   第 5 秒用过（A 被经过，也是第 5 秒）
    └──> D [7,8]             第 9 秒用过
```

| 轮 | 堆里有 | 删掉 | `evicted` | 父节点 |
|---|---|---|---|---|
| 1 | B、C、D | B | 1 | A 还有 C，不放 |
| 2 | C、D | C | 2 | A 变成叶子，放进堆 |
| 3 | A、D | A | 4 | 是 root，不放 |
| 停 | D | | 4 ≥ 3 | |

## 3. 叶子和加锁是两个条件

| 条件 | 判断 | 为什么 |
|---|---|---|
| 是叶子 | `not node.children` | 删中间节点，下面的就走不到了，slot 泄漏 |
| 没加锁 | `node.lock_ref == 0` | 有请求正在用这段 KV |

`a -> b -> c` 都没加锁时，开始只有 `c` 在堆里，删掉 `c` 才轮到 `b`，再到 `a`。

三个节点都算在 `evictable_size()` 里，因为最终都能删到：加锁会一直加到祖先，所以一个节点没加锁，它下面的也一定都没加锁。

父节点放进堆之前，除了这两个条件，还要判断**不是 root**。

## 4. 堆按什么排

`heapq` 只用 `<` 比较，`TreeNode.__lt__` 定义为比较 `last_access_time`，所以 `heappop` 取出的就是最久没用的（LRU）。这个时间在 `match_prefix` 和 `insert` 经过节点时更新。

## 5. 删一个节点要改三个地方

| 记录在哪 | 漏了会怎样 |
|---|---|
| allocator 的空闲列表 | slot 泄漏 |
| 父节点的 `children` | 之后还会命中它，读到别人的 KV，不报错 |
| `_evictable_size` | 调度器算错可用空间 |

`free` 只改空闲列表，不清空显存里的数据，`nvidia-smi` 看到的占用也不会下降。

## 6. 容易写错的地方

- `while` 少了 `and leaves`：不够删时对空堆 `heappop`，报 `IndexError`。
- `del parent.children[cur.key[page_size]]`：取到的是某一个 token，不是索引，会报错或者删错节点。要用 `child_key(page_size)`。
- `heap = heapq.heapify(heap)`：`heapify` 原地修改，返回 `None`。
- 放父节点时不排除 root：树删空后会把 root 也删掉。

## 7. 以后可以优化

现在每次调用都遍历整棵树找叶子。可以改成一直维护没加锁的叶子集合，见 `ROADMAP.md` 的 7c-4。`getleaf` 用的是递归，树特别深时（约 1000 层）会报 `RecursionError`，换成用栈遍历就没有这个问题。
