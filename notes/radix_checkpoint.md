# `checkpoint`：把请求算好的 KV 交给树

对应代码：`python/zsgl/mem_cache/radix_cache.py::RadixCache.checkpoint`，由 `release_kv_cache`（请求结束）和 `Scheduler.process_batch_result`（算完一块）调用。

slot 归谁见 [kv_slot_ownership.md](kv_slot_ownership.md)，加锁见 [prefix_lock_and_admission.md](prefix_lock_and_admission.md)。

## 结论

- 作用：请求算好了一段 KV，登记到树里，**以后这段归树管**，别的请求也能用。
- KV 数据没有移动，也没有复制。变的只是记录：slot 归谁、请求用哪些 slot、锁在哪。
- 整个过程就是：**存进去 → 还掉重复的 → 改用树的 → 换锁**。
- 它不结束请求。做完之后请求仍然锁着这段前缀，可以继续运行。

旧名叫 `cache_unfinished_req`。

## 1. 什么时候调用

| 时机 | 之后 |
|---|---|
| 请求正常结束，在 `release_kv_cache` 里 | 释放零头、解锁、归还 row，KV 留在树里 |
| 长 prompt 算完一块（S6，见 [batch_flow.md](batch_flow.md)） | 请求继续算下一块 |

abort 时 `checkpoint=False`，不调用。

## 2. 三个长度

`start` 和 `prefix_len` 都是"树里有多少"，但**时间不同**：

| 变量 | 含义 |
|---|---|
| `start = req.cache_protected_len` | 请求**上次看树时**，树里有多少。这一段请求直接用了树的 slot |
| `prefix_len`（`insert` 的返回值） | **现在**存的时候，树里原来就有多少，不含这次新存的 |
| `L` | 这次一共交给树多少，`up_to` 按页向下取整 |

两次之间，别的请求可能往树里存了东西，所以 `prefix_len` 可能大于 `start`。它们把请求的 slot 分成几段：

| 段 | 情况 | 怎么办 |
|---|---|---|
| `[0 : start]` | 本来就是树的 | 不动 |
| `[start : prefix_len]` | 树有一份，请求也有一份，**重复** | 还掉请求的，改用树的 |
| `[prefix_len : L]` | 刚存进树的 | 归树了，slot 号不变 |
| `[L : up_to]` | 不满一页的零头，进不了树 | 仍归请求 |

最常见的情况是 `prefix_len == start`，没有重复，什么都不用还。

## 3. 完整的例子

`page_size=1`。

**时刻 1**：树里有 `[1,2]`（slot 10、11）。A 和 B 同时来，内容都是 `[1,2,3,4,5,6]`，都命中 2 个，剩下的各算各的：

```text
A 的 slot = [10,11, 20,21,22,23]     start = 2
B 的 slot = [10,11, 30,31,32,33]     start = 2，锁着节点 [1,2]
             └树的┘  └── 自己的 ──┘
```

**时刻 2**：假设 A 只存了前 4 个就结束了，树变成 `[1,2] → [3,4]`，slot 是 10、11、20、21。

**时刻 3**：`checkpoint(B, up_to=6)`。

### 第 1 步：存进去

```python
L = up_to // self.page_size * self.page_size
key = RadixKey(req.fill_ids[:L])
insert_res = self.insert(InsertParams(key, req.kv_indices[:L]))
prefix_len = insert_res.prefix_len
```

`fill_ids` 是 token（哪段文字），`kv_indices` 是 slot（KV 在哪）。传的是全部，因为树要从 root 往下走才知道挂在哪；但只存树里没有的 `[5,6]` → 32、33。返回 `prefix_len = 4`。

```text
位置：       1   2  |  3   4  |  5   6
B 的 slot： 10  11  | 30  31  | 32  33
树的 slot： 10  11  | 20  21  | 32  33
                 start=2   prefix_len=4
```

### 第 2 步：还掉重复的

```python
start = req.cache_protected_len
if prefix_len > start:
    self.allocator.free(req.kv_indices[start:prefix_len])
```

还掉 B 的 30、31。树的 20、21 和刚存进去的 32、33 都不动。

### 第 3 步：改用树的

```python
match_res = self.match_prefix(MatchPrefixParams(key))
new_node = match_res.last_device_node
req.kv_indices[start:L] = self.path_device_indices(new_node)[start:L]
```

30、31 已经不是 B 的了，要换成树里的那份。B 不知道编号是多少（那是 A 存的），所以要查一次树：

```text
B 的 slot：[10,11, 30,31, 32,33]  →  [10,11, 20,21, 32,33]
```

`kv_indices` 是 `req_to_token` 那一行的 view，改了它，下一次 forward 就会读新的 slot。

### 第 4 步：记下归树的长度

```python
req.cache_protected_len = L
```

前 6 个都归树了，B 结束时不会去释放它们。

### 第 5 步：换锁

```python
self.dec_lock_ref(req.last_node)
self.inc_lock_ref(new_node)
req.last_node = new_node
```

30~33 是 B 自己的时候，`evict` 碰不到它们，不用锁。现在用的 slot 全归树了，就必须锁到最深的节点：

```text
换锁前：root ──> [1,2] lock=1 ──> [3,4] lock=0 ──> [5,6] lock=0    后两段可能被驱逐
换锁后：root ──> [1,2] lock=1 ──> [3,4] lock=1 ──> [5,6] lock=1
```

`inc_lock_ref` 会一路锁到最上面，所以要先放开旧的，否则 `[1,2]` 会被 B 锁两次，但结束时只解锁一次。

## 4. 少了某一步会怎样

| 少了 | 后果 |
|---|---|
| 1 | 没有缓存，下次重算 |
| 2 | 30、31 泄漏 |
| 3 | B 继续读已经归还的 30、31，可能读到别人的 KV |
| 4 | B 结束时把树的 slot 也释放了 |
| 5 | B 还在用的 KV 可能被驱逐 |

## 5. 容易写错的地方

- 第 3 步写在第 2 步前面：重复的 slot 号已经被覆盖，释放的反而是树正在用的 20、21。
- 先 `req.last_node = new_node` 再解锁：解锁的是新节点，旧节点永远锁着。
- 从 0 而不是从 `start` 开始释放：会释放树的 10、11。
- 修改 `fill_ids`：那是请求的 token，`checkpoint` 只读它。
- `disable=True` 时没有提前返回：`insert` 什么都没存，第 3 步会报错。scheduler 关掉缓存时用的是 `ChunkCache`，平时碰不到。
