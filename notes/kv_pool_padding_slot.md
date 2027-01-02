# 为什么 `MHATokenToKVPool` 的 buffer 是 `size + page_size`

对应代码：`python/zsgl/mem_cache/memory_pool.py::MHATokenToKVPool`。

CUDA graph 怎么录制和重放，见 [cuda_graph.md](cuda_graph.md)。

## 结论

- 多出来的空间是一个**垃圾桶**：batch 里用来凑数的 padding token 也会写 KV，得给它们一个写了也不伤人的位置。这个位置约定为 slot 0。
- 需要 padding 的主要原因是 **CUDA graph 的输入形状固定**。KV buffer 自身的形状没有这种要求，`[size, ...]` 的 tensor 完全合法。
- 多的是 `page_size` 而不是 1，因为分配器按页管理：要保留 slot 0，就得保留整个第 0 页。
- `size` 始终表示**真正可用**的 token 数，垃圾桶是额外加的，不占它的名额。

## 1. 垃圾从哪来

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

## 2. 为什么加 `page_size`，不是加 1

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

### 完整例子：上限 1000，`page_size=64`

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

## 3. 谁负责什么

| 组件 | 职责 |
|---|---|
| `MHATokenToKVPool` | 只负责把 buffer 开到 `size + page_size` 行，不需要对 slot 0 做特殊判断 |
| allocator | 空闲列表从 1 开始（token 粒度是 slot 1，paged 是第 1 页），永远不发出保留区 |
| `CudaGraphRunner` | 把 `out_cache_loc` 的 padding 尾部清成 0 |
| `build_page_table` | 让 padding 行的页表指向第 0 页，长度为 1 |

`available_size()` 和 `check_memory()` 都按 `size` 计算，不含保留页。

## 4. 谁会写 slot 0

只有 CUDA graph（S9）：录图时所有行都是 padding，重放时补齐的行是 padding。eager 路径不补齐，不会写它。

S5 就先保留了 slot 0，是因为它决定 slot 的编号规则，allocator、测试和 runner 都依赖它，到 S9 再改牵连很大。

它也不只服务于 decode 的 CUDA graph：upstream 的 prefill graph 按 token 数 padding，同样把 `out_cache_loc` 尾部补 0。

## 5. 代价

每个 token 的 KV 大小是 `2 * head_num * head_dim * layer_num * 每个元素的字节数`。Qwen3-0.6B（8 个 KV head，head_dim 128，28 层，bfloat16）是 112 KiB，所以保留页的开销是：

| page_size | 保留页大小 |
|---|---|
| 1 | 112 KiB |
| 16 | 1.75 MiB |
| 256 | 28 MiB |

## 6. 别的做法

保留 slot 0 是约定，不是唯一解。mini-sglang 同样多开一页（`num_pages + 1`），但把 dummy page 放在**最后**，再让一个 dummy request 的 page table 指向它。

放在开头的好处是 padding 值就是 0，清零即可，不用知道 pool 有多大。

## upstream 对照

位置以 SGLang `1918da6349` 为准，路径相对 `python/sglang/srt/`：

- `mem_cache/memory_pool.py:3164`：注释写明 `size + page_size` 是真实 slot 加上保留的 padding slot，padded / dummy token 写到那里
- `mem_cache/allocator/token.py:42`、`mem_cache/allocator/paged.py:435`：`clear()` 里空闲列表从 1 开始
- `model_executor/cuda_graph_buffer_registry.py:595` 起：`out_cache_loc` 的 padding 策略是 `ZERO`
