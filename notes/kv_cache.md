# KV cache：存在哪、怎么编号、归谁

对应代码：`python/zsgl/mem_cache/memory_pool.py`、`allocator.py`、`common.py`，`python/zsgl/managers/schedule_batch.py::Req`。

相关笔记：prefix cache 见 [radix_cache.md](radix_cache.md)，准入和加锁见 [scheduler.md](scheduler.md) 第 4 节，CUDA graph 见 [execution.md](execution.md) 第 1 节。

一个 token 的 KV 要查两次表才能找到：

```text
req_to_token[请求的行号, 第几个 token]  →  slot 号  →  k_buffer[层][slot]、v_buffer[层][slot]
```

- 第 1 节：`Req` 里的字段各是什么，哪些是 token，哪些是 slot。
- 第 2 节：slot 怎么编号，slot 0 为什么不分配。
- 第 3 节：一个 slot 从分配到释放，归谁管。

## 1. `Req` 里容易混淆的 KV 字段

### 结论

- `fill_ids` 存 **token id**（内容是什么），`kv_indices` / `prefix_indices` 存 **slot 编号**（KV 放在哪）。
- `kv_indices` 是请求的**整行**，`prefix_indices` 只是其中**命中 prefix cache 的那一段**。
- `req_pool_idx` 是**行号**，不是 slot 号。
- 这些字段都不存 K/V 数据，数据在 `MHATokenToKVPool` 里。

### 1.1 一个例子

请求 A 有 5 个 token，前 2 个命中 prefix cache，分到第 3 行，新申请到 slot 20、21、22（`page_size=1`）。`alloc_for_extend` 之后：

```text
位置:               0    1    2    3    4
文字:              我   是   学   生   吗
fill_ids:         [101, 205, 318, 422, 519]             token id
kv_indices:       [  7,   8,  20,  21,  22, 0, 0, ...]  slot 号（表的第 3 行）
                   └ 命中 ┘   └── 新申请 ──┘
prefix_indices:   [  7,   8]                            slot 号

req_pool_idx     = 3
extend_input_len = 3     这一步要计算的 token 数
kv_allocated_len = 5     这一行前 5 格有效
```

### 1.2 字段对照

| 字段 | 存什么 | 长度 / 类型 | 何时设置 |
|---|---|---|---|
| `fill_ids` | token id，`origin_input_ids + output_ids` | list，长度 = token 数 | `init_next_round_input` |
| `prefix_indices` | 命中前缀的 slot 号 | tensor，长度 = 命中长度 | `init_next_round_input`、`add_chunked_req` |
| `extend_input_len` | 这次 prefill 要计算的 token 数 | int | `init_next_round_input`，分块时由 `PrefillAdder` 改小 |
| `req_pool_idx` | 在 `req_to_token` 里的行号 | int 或 `None` | `alloc_for_extend` |
| `kv_indices` | 整行的 slot 号，是表的 **view** | tensor，长度固定为 `max_context_len` | `alloc_for_extend` |
| `kv_allocated_len` | 这一行前多少格有 slot | int | `alloc_for_extend`、`alloc_for_decode` |
| `cache_protected_len` | 前多少格归 prefix cache 所有，释放时不归请求管 | int | `init_next_round_input`、`checkpoint` |

### 1.3 为什么 `prefix_indices` 和 `kv_indices` 要分开

查前缀时请求还在排队，没有 row，结果得先放在 `prefix_indices` 里。准入并拿到 row 之后，再抄进 `kv_indices[:prefix_len]`。

用 `ChunkCache` 时从不命中，`prefix_indices` 是空的。

分块时（S6）它还有一个用途：从第二块开始，`add_chunked_req` 把**已经算好的部分**都放进 `prefix_indices`，当作下一块的前缀。这时用 `ChunkCache` 也不是空的。

### 1.4 `extend_input_len`：这次 prefill 要计算多少 token

不分块时，它就是没命中缓存的那部分：

```text
extend_input_len = len(fill_ids) - len(prefix_indices)

fill_ids:   [我, 是, 学, 生, 吗]
             └命中┘  └─要计算─┘
prefix_len = 2       extend_input_len = 3
```

- 它也是 `alloc_for_extend` 要申请的 slot 数，写入范围是 `kv_indices[prefix_len : prefix_len + extend_input_len]`。
- **至少是 1**：缓存里只有 KV，没有 logits，必须算至少一个 token 才能采样。所以 `init_next_round_input` 用 `fill_ids[:-1]` 去匹配。
- S6 分块时 `PrefillAdder` 会把它改小，所以不要用 `len(fill_ids) - prefix_len` 现算。例如 prompt 有 1000 个 token，每步最多算 256 个：

| 步 | `prefix_len` | `extend_input_len` | 算完后有 KV 的长度 |
|---|---|---|---|
| 1 | 0 | 256 | 256 |
| 2 | 256 | 256 | 512 |
| 3 | 512 | 256 | 768 |
| 4 | 768 | 232 | 1000 |

### 1.5 两个 "cache"

- **KV cache**：K/V 数据本身，在 `MHATokenToKVPool` 里。
- **prefix cache**（`tree_cache`）：不存 K/V 数据，只记录哪段 token 的 KV 在哪些 slot、可以复用。

代码注释里说的"命中 cache"指 prefix cache。

### 1.6 容易写错的地方

- 判断有没有 row 用 `req.req_pool_idx is None`。`if not req.req_pool_idx` 会把合法的第 0 行当成没有。
- `ReqToTokenPool.alloc()` 返回 list，要取 `[0]`。用 int 做下标得到 view，用 list 做下标得到拷贝，写进拷贝不会改到表。
- `kv_indices` 只有前 `kv_allocated_len` 格有效，后面可能是上个请求留下的旧值。
- `fill_ids` 在 decode 时不会自动变长，用它做 `checkpoint` 之前要先更新。

## 2. slot 0：为什么 buffer 是 `size + page_size`

### 结论

- 多出来的空间是一个**垃圾桶**：batch 里用来凑数的 padding token 也会写 KV，得给它们一个写了也不伤人的位置。这个位置约定为 slot 0。
- 需要 padding 的主要原因是 **CUDA graph 的输入形状固定**。KV buffer 自身的形状没有这种要求，`[size, ...]` 的 tensor 完全合法。
- 多的是 `page_size` 而不是 1，因为分配器按页管理：要保留 slot 0，就得保留整个第 0 页。
- `size` 始终表示**真正可用**的 token 数，垃圾桶是额外加的，不占它的名额。

### 2.1 垃圾从哪来

CUDA graph 把一串 GPU 操作录下来反复重放，录制时的 tensor 形状和地址都固定了。所以引擎只为几个 batch size 录图，比如 1、2、4、8，运行时向上凑到最近的一档。

假设有 3 个请求在 decode，用的是 bs=4 的图：

```text
              请求A  请求B  请求C  padding
input_ids       a      b      c      (无意义)
out_cache_loc   6      9      12     0        <- 尾部补 0
```

图里的 `set_kv_buffer` 大致是 `k_buffer[out_cache_loc] = k`，录好后固定写 4 行，不会跳过第 4 行。padding 行算出来的 K/V 没有意义，但**一定会被写到某个 slot**。它的 logits 可以在图外丢掉，写进 KV buffer 的内容却会留下来。

如果 slot 0 可以分配给真实请求，那个请求的 KV 就会被覆盖。这不会报错，只会让输出悄悄变错，而且只在 batch 需要 padding 时出现，很难查。

用一个小脚本模拟上面的写入（请求占着第一个可分配的 slot，其中的值是 111，padding 行写 -999）：

| | 写完后该请求的值 |
|---|---|
| 不保留 slot 0 | -999（被覆盖） |
| 保留 slot 0 | 111（完好） |

多个 padding 行同时写 slot 0 也没关系：谁最后写入不确定，但没有真实请求依赖这个值。

### 2.2 为什么加 `page_size`，不是加 1

第 `p` 页占据的 slot 是 `[p * page_size, (p + 1) * page_size)`。以 `size=8, page_size=4` 为例，可用页数是 `8 // 4 = 2`：

```text
slot:   0  1  2  3 | 4  5  6  7 | 8  9 10 11
页:        第 0 页  |   第 1 页  |   第 2 页
用途:     保留      |    可分配  |    可分配
```

- 可分配的页号是 `1 .. num_pages`，最大的 slot 是 `(2 + 1) * 4 - 1 = 11`，所以 buffer 需要 12 行，即 `size + page_size`。
- 如果只开 `size + 1 = 9` 行，第 2 页的 slot 9、10、11 就越界了。
- 也不能把所有页向后挪 1 个 slot：`slot // page_size` 得到页号、`slot % page_size` 得到页内偏移，这两个关系都会被破坏，而 `free` 和 paged 布局依赖它们。

真正被 padding 写的只有 slot 0，slot 1、2、3 是为了页对齐而闲置的。`page_size=1` 时一页就是一个 slot，公式退化成 `size + 1`。

> `OWNER_GUIDE.md` 里写的可用范围 `1 .. size + page_size - 1` 只对 `page_size=1` 是精确的。paged 时第一个可分配的 slot 是 `page_size`，`DummyModelRunner` 的断言也是按 `>= page_size` 检查的。

#### 完整例子：上限 1000，`page_size=64`

**`size` 是什么**：能分给真实请求的 slot 数，一个 slot 存一个 token 的 KV。它等于"留给 KV 的显存 ÷ 每个 token 的 KV 大小"，也可以用 `--max-total-tokens` 设上限，这里设为 1000。

**第 1 步，向下取整到整页**。分配器只发整页，凑不满一页的行没法用：

```text
1000 // 64 = 15 页
size = 15 * 64 = 960          （舍弃 40 行；不能向上取整，会超出显存或上限）
```

**第 2 步，加上垃圾页**：

```text
第 0 页：    0 ~   63    保留：slot 0 接收垃圾，slot 1 ~ 63 只是跟着闲置
第 1 页：   64 ~  127    ┐
...                      ├ 15 页，正好 960 行，给请求用
第 15 页： 960 ~ 1023    ┘

buffer 行数 = 960 + 64 = 1024 = size + page_size
```

**换成别的行数会怎样**：

| buffer 行数 | 结果 |
|---|---|
| `size` = 960 | 只有 15 页，第 0 页又不能发，请求只能用 14 页（896 行），比 `size` 少一页 |
| `size + 1` = 961 | 第 15 页需要 960 ~ 1023，只有第 960 行存在，其余越界 |
| `size + page_size` = 1024 | 正好 |

再看两组数：

| 上限 | page_size | 可用页数 | size | buffer 行数 | 请求可用的 slot |
|---|---|---|---|---|---|
| 10000 | 64 | 156 | 9984 | 10048 | 64 ~ 10047 |
| 8 | 4 | 2 | 8 | 12 | 4 ~ 11 |

**取整在哪里做**：`ModelRunner` 的 `profile_max_num_token`（GPU 上由 `compute_max_total_num_tokens` 计算），所以引擎传给 pool 和 allocator 的 `size` 一定满足 `size % page_size == 0`。这是调用方保证的，类本身不检查。如果直接传 `size=1000`，不会越界，但实际只能发 960 行，`check_memory()` 里"空闲 + 缓存 == 总数"就对不上了。

### 2.3 谁负责什么

| 组件 | 职责 |
|---|---|
| `MHATokenToKVPool` | 只负责把 buffer 开到 `size + page_size` 行，不需要对 slot 0 做特殊判断 |
| allocator | 空闲列表从 1 开始（token 粒度是 slot 1，paged 是第 1 页），永远不发出保留区 |
| `CudaGraphRunner` | 把 `out_cache_loc` 的 padding 尾部清成 0 |
| `build_page_table` | 让 padding 行的页表指向第 0 页，长度为 1 |

`available_size()` 和 `check_memory()` 都按 `size` 计算，不含保留页。

### 2.4 谁会写 slot 0

只有 CUDA graph（S9）：录图时所有行都是 padding，重放时补齐的行是 padding。eager 路径不补齐，不会写它。

S5 就先保留了 slot 0，是因为它决定 slot 的编号规则，allocator、测试和 runner 都依赖它，到 S9 再改牵连很大。

它也不只服务于 decode 的 CUDA graph：upstream 的 prefill graph 按 token 数 padding，同样把 `out_cache_loc` 尾部补 0。

### 2.5 代价

每个 token 的 KV 大小是 `2 * head_num * head_dim * layer_num * 每个元素的字节数`。Qwen3-0.6B（8 个 KV head，head_dim 128，28 层，bfloat16）是 112 KiB，所以保留页的开销是：

| page_size | 保留页大小 |
|---|---|
| 1 | 112 KiB |
| 16 | 1.75 MiB |
| 256 | 28 MiB |

### 2.6 别的做法

保留 slot 0 是约定，不是唯一解。mini-sglang 同样多开一页（`num_pages + 1`），但把 dummy page 放在**最后**，再让一个 dummy request 的 page table 指向它。

放在开头的好处是 padding 值就是 0，清零即可，不用知道 pool 有多大。

### upstream 对照

位置以 SGLang `1918da6349` 为准，路径相对 `python/sglang/srt/`：

- `mem_cache/memory_pool.py:3164`：注释写明 `size + page_size` 是真实 slot 加上保留的 padding slot，padded / dummy token 写到那里
- `mem_cache/allocator/token.py:42`、`mem_cache/allocator/paged.py:435`：`clear()` 里空闲列表从 1 开始
- `model_executor/cuda_graph_buffer_registry.py:595` 起：`out_cache_loc` 的 padding 策略是 `ZERO`

## 3. slot 的一生：现在归谁，由谁释放

### 结论

- 任何时刻，一个 slot 只有**一个主人**：空闲（allocator）、请求、树。
- `insert` 不释放 slot，只是把它从请求**转给树**，KV 留在显存里等着复用。
- 归树的只能由 `evict` 释放；归请求的由 `checkpoint` / `release_kv_cache` 释放。分界线是 `cache_protected_len`。

### 3.1 状态变化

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

### 3.2 什么时候释放

| 情况 | 释放哪些 | 谁来释放 |
|---|---|---|
| 树里已经有同样的前缀 | `kv_indices[cache_protected_len : prefix_len]` | `checkpoint` |
| 不满一页的零头，进不了树 | `kv_indices[cache_protected_len : kv_allocated_len]` | `release_kv_cache` |
| 请求被 abort，不存进树 | 同上 | `release_kv_cache(checkpoint=False)` |
| 空闲 slot 不够 | 最久没用、没加锁的叶子 | `evict` |

第二行的 `cache_protected_len` 是 `checkpoint` 更新**之后**的值，所以只剩零头。

### 3.3 重复的 slot

树里已有 `[1,2,3,4]`（slot 10~13），现在插入 `[1,2,3,4,5,6]`，`insert` 返回 `prefix_len=4`，只存 `[5,6]`。前 4 个要不要释放，取决于请求手里是哪几个 slot：

| | 请求的 slot | `cache_protected_len` | 释放 `[cache_protected_len : 4]` |
|---|---|---|---|
| 开始时命中了 | `[10,11,12,13, 24,25]` | 4 | 空的，什么都不释放 |
| 开始时没命中，自己又算了一份 | `[20,21,22,23, 24,25]` | 0 | 20~23 |

第二种出现在两个相同开头的请求几乎同时开始：B 查的时候 A 还没存进树。两份 KV 内容相同，留一份就行。

释放 20~23 之后，`checkpoint` 还要重新 `match_prefix`，把请求那一行的 20~23 改成 10~13，否则请求继续运行时会读到已经释放的 slot。

`insert` 自己不能释放，因为只看参数分不清是上面哪一种，只能用 `prefix_len` 告诉调用方。

### 3.4 容易写错的地方

- 从 0 开始释放，而不是从 `cache_protected_len`：命中的情况下，会把树的 10~13 释放掉，别的请求就可能覆盖它们。
- 忽略 `prefix_len`：20~23 没有主人，泄漏。不会报错，只是可用的 KV 越来越少，空闲时 `check_memory()` 能查出来。
- `insert` 存 `value` 时不 `.clone()`：`kv_indices` 是 `req_to_token` 那一行的 view，这一行分给别的请求后，树里的 slot 号会跟着变。
- `insert` 之后马上释放全部 slot：树还指着它们，下次命中读到的是别人的 KV。
