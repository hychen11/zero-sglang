# `Req` 里容易混淆的 KV 字段

对应代码：`python/zsgl/managers/schedule_batch.py::Req`，主要在 `python/zsgl/mem_cache/common.py` 里读写。

slot 0 为什么不分配，见 [kv_pool_padding_slot.md](kv_pool_padding_slot.md)。

## 结论

- `fill_ids` 存 **token id**（内容是什么），`kv_indices` / `prefix_indices` 存 **slot 编号**（KV 放在哪）。
- `kv_indices` 是请求的**整行**，`prefix_indices` 只是其中**命中 prefix cache 的那一段**。
- `req_pool_idx` 是**行号**，不是 slot 号。
- 这些字段都不存 K/V 数据，数据在 `MHATokenToKVPool` 里。

## 1. 一个例子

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

## 2. 字段对照

| 字段 | 存什么 | 长度 / 类型 | 何时设置 |
|---|---|---|---|
| `fill_ids` | token id，`origin_input_ids + output_ids` | list，长度 = token 数 | `init_next_round_input` |
| `prefix_indices` | 命中前缀的 slot 号 | tensor，长度 = 命中长度 | `init_next_round_input`、`add_chunked_req` |
| `extend_input_len` | 这次 prefill 要计算的 token 数 | int | `init_next_round_input`，分块时由 `PrefillAdder` 改小 |
| `req_pool_idx` | 在 `req_to_token` 里的行号 | int 或 `None` | `alloc_for_extend` |
| `kv_indices` | 整行的 slot 号，是表的 **view** | tensor，长度固定为 `max_context_len` | `alloc_for_extend` |
| `kv_allocated_len` | 这一行前多少格有 slot | int | `alloc_for_extend`、`alloc_for_decode` |
| `cache_protected_len` | 前多少格归 prefix cache 所有，释放时不归请求管 | int | `init_next_round_input`、`checkpoint` |

## 3. 为什么 `prefix_indices` 和 `kv_indices` 要分开

查前缀时请求还在排队，没有 row，结果得先放在 `prefix_indices` 里。准入并拿到 row 之后，再抄进 `kv_indices[:prefix_len]`。

用 `ChunkCache` 时从不命中，`prefix_indices` 是空的。

分块时（S6）它还有一个用途：从第二块开始，`add_chunked_req` 把**已经算好的部分**都放进 `prefix_indices`，当作下一块的前缀。这时用 `ChunkCache` 也不是空的。

## 4. `extend_input_len`：这次 prefill 要计算多少 token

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

## 5. 两个 "cache"

- **KV cache**：K/V 数据本身，在 `MHATokenToKVPool` 里。
- **prefix cache**（`tree_cache`）：不存 K/V 数据，只记录哪段 token 的 KV 在哪些 slot、可以复用。

代码注释里说的"命中 cache"指 prefix cache。

## 6. 容易写错的地方

- 判断有没有 row 用 `req.req_pool_idx is None`。`if not req.req_pool_idx` 会把合法的第 0 行当成没有。
- `ReqToTokenPool.alloc()` 返回 list，要取 `[0]`。用 int 做下标得到 view，用 list 做下标得到拷贝，写进拷贝不会改到表。
- `kv_indices` 只有前 `kv_allocated_len` 格有效，后面可能是上个请求留下的旧值。
- `fill_ids` 在 decode 时不会自动变长，用它做 `checkpoint` 之前要先更新。
