# 笔记索引

按顺序读，后面的会用到前面的概念。每节先写结论，再用例子解释。

| # | 笔记 | 阶段 | 回答什么 |
|---|---|---|---|
| 0 | [overview.md](overview.md) | 全部 | 一个请求从进来到返回文字的完整过程；`Req` 的一生；几种数据结构的关系 |
| 1 | [kv_cache.md](kv_cache.md) | S5 | `Req` 的 KV 字段各是什么；slot 0 留给谁；一个 slot 归谁，由谁释放 |
| 2 | [radix_cache.md](radix_cache.md) | S7 | 子节点怎么索引；KV 怎么交给树；不够时删谁 |
| 3 | [scheduler.md](scheduler.md) | S4、S6 | 一步做了什么；谁先来，放不放得下；长 prompt 怎么分块；取消和抢占 |
| 4 | [execution.md](execution.md) | S8、S9 | decode 怎么录制和重放；怎么减少 kernel 数量；瓶颈在哪 |

性能数据在 [benchmark/results](../benchmark/results/README.md)，进度在 [ROADMAP.md](../ROADMAP.md)。
