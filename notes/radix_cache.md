# Radix cache：复用相同前缀的 KV

对应代码：`python/zsgl/mem_cache/radix_cache.py`。

相关笔记：slot 归谁、由谁释放见 [kv_cache.md](kv_cache.md) 第 3 节，准入时的加锁见 [scheduler.md](scheduler.md) 第 4 节。

## 结论

- 树只记录"哪段 token 的 KV 在哪些 slot"，**不存 K/V 数据**。
- 树的三个动作：**查**（`match_prefix`）、**存**（`checkpoint` → `insert`）、**删**（`evict`）。
- **查**：`child_key` 决定走哪个子节点，`_match_len` 决定命中多少。子节点只按**第一页**索引。
- **存**：存进去 → 还掉重复的 → 改用树的 → 换锁。KV 数据不移动，也不复制；请求还能继续运行。
- **删**：只删**没加锁的叶子**，最久没用的先删，删够就停。

一个请求经过它的顺序：

```text
init_next_round_input   match_prefix   查命中多少，不加锁
add_one_req             inc_lock_ref   准入，锁住命中的前缀
alloc_*                 evict          空闲 slot 不够时才删
算完一块，或请求结束      checkpoint     把算好的 KV 交给树
请求结束                 dec_lock_ref   解锁，KV 留在树里
```

## 1. 索引：`child_key`

### 两个都叫 key 的东西

`page_size=4`，一个节点存了 12 个 token：

```text
node.key         = [1,2,3,4, 5,6,7,8, 9,10,11,12]   完整内容
child_key(4)     = (1,2,3,4)                        只有第一页
parent.children  = {(1,2,3,4): node}
```

| | 是什么 | 长度 |
|---|---|---|
| `node.key` | 节点存的完整 token（`RadixKey`） | `page_size` 的整数倍 |
| `child_key(page_size)` | `children` 里的索引，必须 hashable | 固定一页 |

`child_key` 的四种结果：

| | 没有 `extra_key` | `extra_key="a"` |
|---|---|---|
| `page_size=1` | `1` | `("a", 1)` |
| `page_size=4` | `(1,2,3,4)` | `("a", (1,2,3,4))` |

### 为什么第一页就够了

同一个父节点下，不会有两个子节点的第一页相同。如果相同，它们就有公共前缀，插入时已经被 split 出一个共同的父节点了：

```text
不会出现：parent ──> [1,2,3,4, 5,6,7,8]
               └──> [1,2,3,4, 9,9,9,9]

会变成：  parent ──> [1,2,3,4] ──> [5,6,7,8]
                            └────> [9,9,9,9]
```

也不能拿整个 `node.key` 当索引：查 `[1,2,3,4,9,9,9,9]` 时会找不到 `[1,2,3,4,5,6,7,8]`，也就发现不了前 4 个相同。

### split 时旧的子节点怎么去掉

`page_size=1`，把 `[1,2,3,4]` 在 2 处切开。前半段 `[1,2]` 的 `child_key` 还是 `1`：

```text
切之前：parent.children = {1: node}
赋值：  parent.children[newKey.child_key(page_size)] = newNode
切之后：parent.children = {1: newNode}
```

`node` 没有被删除，它截短成 `[3,4]`，重新挂到 `newNode` 下面。

`page_size>1` 时也成立，因为只在页边界上切，前半段至少有一整页，第一页不变。

### 容易写错的地方

- `parent.children[newKey] = newNode`：用 `RadixKey` 对象当索引**不会报错**，但 `match_prefix` 按 `child_key` 找，永远找不到它；旧的 `node` 也还留在索引 `1` 上。
- `child_key` 返回 list：不是 hashable 的，会报 `unhashable type: 'list'`，要转成 tuple。
- 切片时丢了 `extra_key`：不同命名空间的 `child_key` 会变得相同，互相命中对方的 KV。

## 2. 存：`checkpoint`

请求算好了一段 KV，登记到树里，**以后这段归树管**，别的请求也能用。变的只是记录：slot 归谁、请求用哪些 slot、锁在哪。旧名叫 `cache_unfinished_req`。

### 什么时候调用

| 时机 | 之后 |
|---|---|
| 请求正常结束，在 `release_kv_cache` 里 | 释放零头、解锁、归还 row，KV 留在树里 |
| 长 prompt 算完一块（S6，见 [scheduler.md](scheduler.md) 第 5 节） | 请求继续算下一块 |

abort 时 `checkpoint=False`，不调用。

### 三个长度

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

### 完整的例子

`page_size=1`。

**时刻 1**：树里有 `[1,2]`（slot 10、11）。A 和 B 同时来，内容都是 `[1,2,3,4,5,6]`，都命中 2 个，剩下的各算各的：

```text
A 的 slot = [10,11, 20,21,22,23]     start = 2
B 的 slot = [10,11, 30,31,32,33]     start = 2，锁着节点 [1,2]
             └树的┘  └── 自己的 ──┘
```

**时刻 2**：假设 A 只存了前 4 个就结束了，树变成 `[1,2] → [3,4]`，slot 是 10、11、20、21。

**时刻 3**：`checkpoint(B, up_to=6)`。

#### 第 1 步：存进去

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

#### 第 2 步：还掉重复的

```python
start = req.cache_protected_len
if prefix_len > start:
    self.allocator.free(req.kv_indices[start:prefix_len])
```

还掉 B 的 30、31。树的 20、21 和刚存进去的 32、33 都不动。

#### 第 3 步：改用树的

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

#### 第 4 步：记下归树的长度

```python
req.cache_protected_len = L
```

前 6 个都归树了，B 结束时不会去释放它们。

#### 第 5 步：换锁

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

### 少了某一步会怎样

| 少了 | 后果 |
|---|---|
| 1 | 没有缓存，下次重算 |
| 2 | 30、31 泄漏 |
| 3 | B 继续读已经归还的 30、31，可能读到别人的 KV |
| 4 | B 结束时把树的 slot 也释放了 |
| 5 | B 还在用的 KV 可能被驱逐 |

### 容易写错的地方

- 第 3 步写在第 2 步前面：重复的 slot 号已经被覆盖，释放的反而是树正在用的 20、21。
- 先 `req.last_node = new_node` 再解锁：解锁的是新节点，旧节点永远锁着。
- 从 0 而不是从 `start` 开始释放：会释放树的 10、11。
- 修改 `fill_ids`：那是请求的 token，`checkpoint` 只读它。
- `disable=True` 时没有提前返回：`insert` 什么都没存，第 3 步会报错。scheduler 关掉缓存时用的是 `ChunkCache`，平时碰不到。

## 3. 删：`evict`

- 每次删**整个叶子**，所以可能多删；能删的不够时会少删。返回**实际**删的数量，不报错，也不等待。
- 删掉一个节点后，父节点可能变成新的叶子，要在同一次调用里接着考虑它。

### 流程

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

### 一个例子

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

### 叶子和加锁是两个条件

| 条件 | 判断 | 为什么 |
|---|---|---|
| 是叶子 | `not node.children` | 删中间节点，下面的就走不到了，slot 泄漏 |
| 没加锁 | `node.lock_ref == 0` | 有请求正在用这段 KV |

`a -> b -> c` 都没加锁时，开始只有 `c` 在堆里，删掉 `c` 才轮到 `b`，再到 `a`。

三个节点都算在 `evictable_size()` 里，因为最终都能删到：加锁会一直加到祖先，所以一个节点没加锁，它下面的也一定都没加锁。

父节点放进堆之前，除了这两个条件，还要判断**不是 root**。

### 堆按什么排

`heapq` 只用 `<` 比较，`TreeNode.__lt__` 定义为比较 `last_access_time`，所以 `heappop` 取出的就是最久没用的（LRU）。这个时间在 `match_prefix` 和 `insert` 经过节点时更新。

### 删一个节点要改三个地方

| 记录在哪 | 漏了会怎样 |
|---|---|
| allocator 的空闲列表 | slot 泄漏 |
| 父节点的 `children` | 之后还会命中它，读到别人的 KV，不报错 |
| `_evictable_size` | 调度器算错可用空间 |

`free` 只改空闲列表，不清空显存里的数据，`nvidia-smi` 看到的占用也不会下降。

### 容易写错的地方

- `while` 少了 `and leaves`：不够删时对空堆 `heappop`，报 `IndexError`。
- `del parent.children[cur.key[page_size]]`：取到的是某一个 token，不是索引，会报错或者删错节点。要用 `child_key(page_size)`。
- `heap = heapq.heapify(heap)`：`heapify` 原地修改，返回 `None`。
- 放父节点时不排除 root：树删空后会把 root 也删掉。

### 以后可以优化

现在每次调用都遍历整棵树找叶子。可以改成一直维护没加锁的叶子集合，见 `ROADMAP.md` 的 7c-4。`getleaf` 用的是递归，树特别深时（约 1000 层）会报 `RecursionError`，换成用栈遍历就没有这个问题。
