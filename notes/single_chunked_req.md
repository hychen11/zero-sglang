# 为什么同一时间只有一个没算完的 chunked 请求

对应代码：`python/zsgl/managers/schedule_policy.py::PrefillAdder`、`python/zsgl/managers/scheduler.py`。

相关笔记：准入检查见 [prefix_lock_and_admission.md](prefix_lock_and_admission.md)，KV 字段见 [req_kv_fields.md](req_kv_fields.md)。

## 结论

- `chunked_prefill_size` 限制的是**一步里所有请求合计**算多少 token，不是每个请求切多大。
- 请求被切，说明这一步的预算不够了，所以一步最多切出一个。
- 没算完的请求下一步**最先**用预算，它算完之前，别人不会被切。所以一个 `chunked_req` 变量就够，不需要列表。

## 1. 一步最多切出一个

`rem_chunk_tokens` 是这一步的剩余预算，每准入一个请求就扣减。例：预算 100，`page_size=1`，A=30、B=50、C=200。

| 步 | 请求 | 这步算 | 剩余预算 | 结果 |
|---|---|---|---|---|
| 1 | A | 30 | 70 | `CONTINUE` |
| 1 | B | 50 | 20 | `CONTINUE` |
| 1 | C | 20 | 0 | 被切，返回 `OTHER`，停止准入 |
| 2 | C | 100 | 0 | 没算完 |
| 3 | C | 80 | 20 | 算完，剩下的 20 可以给别人 |

## 2. 两个变量

| 变量 | 含义 | 活多久 |
|---|---|---|
| `scheduler.chunked_req` | 还没算完的请求 | 跨步，直到算完或 abort |
| `adder.new_chunked_req` | **这一步新切出来**的请求 | 只有这一步，adder 用完就丢 |

请求被准入后就离开了 `waiting_queue`，所以 scheduler 必须自己记住它，否则剩下的部分没人接着算。

## 3. 交接

同一步里，旧的可能算完，新的又被切出来。接上面的第 3 步：C 算完后剩 20，D=200 进来，被切成 20。

```text
add_chunked_req(C)  → 返回 None        scheduler.chunked_req = None
add_one_req(D)      → 返回 OTHER       adder.new_chunked_req = D
这一步结束                              scheduler.chunked_req = D
```

如果 C 没算完，`add_chunked_req` 返回 C，`chunked_req` 不变，这一步也不会切出新的。

## 4. `has_chunked_req` 挡什么

`page_size > 1` 时，切点要对齐到页边界，预算可能剩下不到一页。例：`page_size=4`，预算 10，C 只算 8，剩 2。

- 后面的请求 2 个 token 以内就能算完：可以准入，不用切。
- 放不下、需要切：`has_chunked_req=True`，直接返回 `OTHER`。

按现在的规则，剩余不到一页时，对齐后的长度本来就是 0，也切不出来。所以这个判断是一道保险：把"只有一个"写明确，避免新请求覆盖掉还没算完的 `chunked_req`。

## 5. 只留一个的好处

算到一半的请求占着 KV，却还不能输出 token。同时留很多个，KV 被占住，谁都出不来；集中算完一个，它就能尽早输出第一个 token。
