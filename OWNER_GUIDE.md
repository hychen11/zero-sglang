# Owner 手写指南（S4 / S5 / S6 / S7a / S7b）

agent 部分（S1、S2 的模型侧、S3、ModelRunner、Engine）已经实现，测试全绿。剩下的就是本文列出的手写部分：它们都是只有签名和 docstring 的骨架，函数体是 `raise NotImplementedError`，对应的红色测试共 **131 个**，默认 skip。

> 这些红色测试已经用一份一次性参考实现（没有提交）跑过，212 个测试全部通过。也做过变异测试：故意注入"漏释放尾部、prefix 没写进 row、paged decode 不换页、忽略 KV 预算、abort 泄漏、先 decode 后 prefill、准入时不加锁、batch 不过滤"等 bug，每种都会让若干测试失败。所以测试变红，基本可以认为是实现有问题；如果你认为是测试本身写错了，告诉 agent。

## 推荐顺序

| 步骤 | 写什么 | 文件 | 测试命令 | 数量 |
|---|---|---|---|---|
| 1 | **S5** `ReqToTokenPool`、`MHATokenToKVPool` | `mem_cache/memory_pool.py` | `pytest -q tests/mem_cache/test_memory_pool.py --run-kv` | 9 |
| 2 | **S5** `TokenToKVPoolAllocator`、`PagedTokenToKVPoolAllocator` | `mem_cache/allocator.py` | `pytest -q tests/mem_cache/test_allocator.py --run-kv` | 17 |
| 3 | **S5** `ChunkCache` | `mem_cache/chunk_cache.py` | `pytest -q tests/mem_cache/test_chunk_cache.py --run-kv` | 2 |
| 4 | **S7a** radix tree | `mem_cache/radix_cache.py` | `pytest -q tests/mem_cache/test_radix_cache.py --run-radix` | 33 |
| 5 | **S7b** `release_kv_cache`、`evict_from_tree_cache`（以及你自己需要的 alloc 辅助函数） | `mem_cache/common.py` | `pytest -q tests/mem_cache/test_common.py --run-kv --run-glue --run-radix` | 7 |
| 6 | **S4** `Req.init_next_round_input`、`ScheduleBatch.prepare_for_extend/decode`、`filter_batch`、`merge_batch`、`SchedulePolicy`、`PrefillAdder`、`Scheduler` 的 5 个 owner 方法 | `managers/schedule_batch.py`、`managers/schedule_policy.py`、`managers/scheduler.py` | `pytest -q tests/managers --run-sched --run-kv --run-glue -m "not radix and not chunked"` | 18 |
| 7 | S4 + radix 联调 | 同上 | `pytest -q tests/managers --run-sched --run-kv --run-glue --run-radix -m "not chunked"` | +24 |
| 8 | **S6** chunked prefill | `PrefillAdder.add_chunked_req`，以及 scheduler 里的 `chunked_req` 分支 | `pytest -q tests/managers --run-owner -m "not gpu"` | +14 |
| 9 | GPU 端到端（Qwen3-0.6B，fp32） | — | `pytest -q tests/managers/test_scheduler_gpu.py --run-owner` | 7 |
| 10 | 全部 | — | `pytest -q --run-owner` | 131 + 已有的绿灯测试 |

每个开关也可以用环境变量打开，例如 `ZSGL_RUN_KV=1`；`--run-owner` 会打开全部开关。一个测试只有在它带的所有 owner marker 都打开时才会运行，比如 scheduler 的 radix 用例同时要求 `sched`、`kv`、`glue`、`radix` 四个都打开。

## 写完之后

1. 某个 Stage 全绿后，把它的 marker 从 `tests/conftest.py` 的 `OWNER_MARKERS` 里删掉，这些测试就会进入默认运行和 CI。
2. S4 完成后，把 `server_args.py` 里 `engine` 的默认值从 `"naive"` 改成 `"scheduler"`。然后跑 `python -m zsgl` 和 `python benchmark/offline/bench.py --engine scheduler`，后者就是 S4 的验收项（256 条序列，输入和输出长度都在 100–1024 之间）。

## 一步 `step()` 里发生了什么

```
Scheduler.step()                                   # 🤖 已实现
  batch = get_next_batch_to_run()                  # 👤
    ├─ 上一步是 EXTEND → last_batch.filter_batch(chunked_req_to_exclude=chunked_req)
    │                     → running_batch.merge_batch(last_batch)
    ├─ get_new_batch_prefill()                     # 👤 prefill 优先
    │    PrefillAdder(...)；有 chunked_req 时先 add_chunked_req
    │    对 waiting_queue 里的每个请求：req.init_next_round_input(tree_cache)
    │                                  → adder.add_one_req(req)
    │    ScheduleBatch.init_new(can_run_list).prepare_for_extend()
    └─ 没有新的 prefill → update_running_batch(running_batch)
                           → filter_batch() + prepare_for_decode()
  result = run_batch(batch)                        # 🤖 ForwardBatch.init_new → forward → sample
  process_batch_result(batch, result)              # 👤 追加 token → check_finished → stream_output
                                                   #    → 结束的请求调用 release_kv_cache
                                                   #    → chunked 请求做 checkpoint
```

## 你的代码要遵守的约定（测试依赖这些）

**S5**
- `req_to_token` 是 **int64** 的 `[size, max_context_len]`（upstream 用 int32，这里用 int64，这样 row 可以直接当 `req.kv_indices` 交给 radix tree，不用转类型）。
- **slot 0（也就是第 0 页）保留不分配**。可用的 slot 是 `1 .. size + page_size - 1`；KV buffer 的形状是 `[size + page_size, head_num, head_dim]`。
- 所有 `alloc*` 都是 all-or-nothing：不够就返回 `None`，并且什么都不拿。
- paged 布局：位置 j 必须落在页内偏移 `j % page_size` 处。`alloc_extend` 先填满 `last_loc` 所在页的剩余部分，再拿新页。`free(indices)` 按页释放，即 `unique(indices // page_size)`。

**S4 / S7b：Req 上的 KV 字段**（定义在 `schedule_batch.py`，你来维护它们）
- `req_pool_idx`：请求占用的 `req_to_token` 行号；`kv_indices`：这一行的 **view**。radix 的 `checkpoint` 会直接改写它。
- `prefix_indices`：`match_prefix` 命中的 KV 下标。
- `extend_input_len`：这次要计算的 token 数。chunk 时是这一块的大小。
- `kv_allocated_len`：row 里前多少个位置已经有 KV slot。
- `cache_protected_len`：前缀里归树所有的长度，请求释放时不负责这一段。
- `last_node`：请求持锁的树节点。在 `PrefillAdder` 准入时 `inc_lock_ref`，`release_kv_cache` 时 `dec_lock_ref`。
- 请求结束时，已经有 KV 的长度是 `len(fill_ids) - 1`：最后一个输出 token 从来没有被喂回模型。

**S4：输出与生命周期**
- 每往 `req.output_ids` 追加一个 token、并调用过 `req.check_finished()` 之后，调用一次 `self.stream_output(req)`。
- abort 不产生任何 `StepOutput`；释放 KV 时 `checkpoint=False`；之后这个请求不能再被调度。
- 空闲时 `check_memory()` 必须通过：`allocator.available_size() + tree_cache.total_size() == max_total_num_tokens`，没有被锁住的节点，所有 row 都已归还。
- 不需要 retraction：`PrefillAdder` 要为运行中和本步新准入的请求预留它们剩余 `max_new_tokens` 所需的 KV（`new_token_ratio=1.0`），`page_size > 1` 时按整页向上取整。
- 有 `chunked_req` 时，每一步都是 prefill 步。一步里计算的新 token 总数 ≤ `chunked_prefill_size`；中间的 chunk 不输出 token。

## 调试工具

- `tests/utils/dummy_runner.py::DummyModelRunner`：CPU 上的"模型"。它的输出由"沿 `req_to_token → slot` 读回的整段序列"决定，所以 KV 放错、slot 被别的请求覆盖、用了 slot 0、paged 偏移不对，都会直接变成 token 不一致，或者一条带说明的断言失败。
- `runner.forward_log`：记录每次 forward 的模式、batch size、`prefix_lens`、`extend_lens`、`seq_lens`、行号。
- `scheduler.check_memory()`：检查泄漏。
- radix 树的不变式：`tests/mem_cache/test_radix_cache.py::check_invariants`。

## upstream 对照

| 你写的 | SGLang |
|---|---|
| `memory_pool.py` | `srt/mem_cache/memory_pool.py` |
| `allocator.py` | `srt/mem_cache/allocator/token.py`、`allocator/paged.py` |
| `chunk_cache.py` | `srt/mem_cache/chunk_cache.py` |
| `radix_cache.py` | `srt/mem_cache/radix_cache.py` |
| `common.py` | `srt/mem_cache/common.py` |
| `schedule_batch.py` 的 owner 方法 | `srt/managers/schedule_batch.py` |
| `schedule_policy.py` | `srt/managers/schedule_policy.py` |
| `scheduler.py` 的 owner 方法 | `srt/managers/scheduler.py`（`get_next_batch_to_run`、`get_new_batch_prefill`、`update_running_batch`、`process_batch_result_*`） |
