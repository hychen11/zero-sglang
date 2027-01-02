# 笔记索引

每篇先写结论，再用例子解释。按下面的顺序读，后面的会用到前面的概念。

## 1. KV 存在哪（S5）

| 笔记 | 回答什么 |
|---|---|
| [req_kv_fields.md](req_kv_fields.md) | `Req` 里的 `fill_ids`、`kv_indices`、`prefix_indices` 各是什么 |
| [kv_pool_padding_slot.md](kv_pool_padding_slot.md) | KV buffer 为什么多开一页，slot 0 留给谁 |
| [kv_slot_ownership.md](kv_slot_ownership.md) | 一个 slot 现在归谁，由谁释放 |

## 2. Prefix cache（S7）

| 笔记 | 回答什么 |
|---|---|
| [radix_child_key.md](radix_child_key.md) | 子节点为什么只按第一页索引 |
| [radix_checkpoint.md](radix_checkpoint.md) | 请求怎么把算好的 KV 交给树 |
| [radix_evict.md](radix_evict.md) | KV 不够时删谁 |

## 3. 调度（S4、S6）

| 笔记 | 回答什么 |
|---|---|
| [scheduler_loop.md](scheduler_loop.md) | 一步 `step()` 做了什么 |
| [schedule_policy_and_batch.md](schedule_policy_and_batch.md) | 谁先来，放不放得下，怎么变成 tensor |
| [prefix_lock_and_admission.md](prefix_lock_and_admission.md) | 准入时为什么要查两次 |
| [batch_flow.md](batch_flow.md) | 请求怎么在 `new_batch` 和 `running_batch` 之间流动，长 prompt 怎么分块，为什么只有一个 `chunked_req` |

## 4. 执行（S8、S9）

| 笔记 | 回答什么 |
|---|---|
| [cuda_graph.md](cuda_graph.md) | decode 怎么录制和重放，哪些环节进图，一次 token 不一致的排查 |
| [kernel_fusion.md](kernel_fusion.md) | 怎么把多个 kernel 合成一个，和 CUDA graph 是什么关系 |

性能数据在 [benchmark/results](../benchmark/results/README.md)，进度在 [ROADMAP.md](../ROADMAP.md)。
