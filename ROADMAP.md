# zero-sglang Roadmap

## 目标

两步走：

1. **2–3 周内**从零手写 zero-sglang：先做出一个"最小 SGLang"（Part A），再由 agent 补齐到 [mini-sglang](https://github.com/sgl-project/mini-sglang) 的功能集（Part B）。
2. **之后转向给 upstream [SGLang](https://github.com/sgl-project/sglang) 贡献代码**。因此 zero-sglang 的模块划分和类名尽量**直接采用 SGLang 的命名**，让手写过的每个概念都能一对一映射到 SGLang 源码。

实现路线参照 [zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang) Part II 的"问题驱动、增量实现"：每个阶段先看清当前版本的瓶颈，只引入一个主要机制，再用正确性测试或 benchmark 证明它有效。每个阶段单独完成、单独测试、单独提交。

> 参考仓库（只读，不修改）：
> - mini-sglang：`/home/essie/Desktop/mini-sglang`（下文 `minisgl/...` 指 `python/minisgl/...`；`tests/`、`benchmark/`、`docs/` 开头的路径相对仓库根）
> - SGLang upstream：`/home/essie/Desktop/sglang`（下文 `srt/...` 指 `python/sglang/srt/...`；所有引用路径已于 2026-12-06 在本地 checkout `1918da6349` 上核实存在）
> - zero-to-sglang：`/home/essie/Desktop/zero-to-sglang/course-material/ch/`（下文简写 `z2s/`）
> - zero_vllm：`/home/essie/Desktop/zero_vllm`（同一作者的姊妹项目，沿用其"每个 milestone 一个 commit + 固定验收命令"的做法）

## 分工标记

| 标记 | 含义 |
|---|---|
| 👤 owner | **核心算法由 owner 亲手写**（2026-12-09 调整）：S4 调度核心（`Scheduler` 的 `get_next_batch_to_run` / `get_new_batch_prefill` / `update_running_batch` / `process_batch_result` / `abort`，`ScheduleBatch` 的 `prepare_for_*` / `filter_batch` / `merge_batch`，`Req.init_next_round_input`，`SchedulePolicy`、`PrefillAdder`）、**S5 全部**（`ReqToTokenPool`、`MHATokenToKVPool`、两个 allocator、`ChunkCache`）、**S6** chunked prefill、**S7a** radix tree、**S7b** 胶水（`mem_cache/common.py`）、S7c |
| 🤖 agent | 其余全部：S0–S3、S4/S5 中的模型侧与外壳（`ForwardBatch`、attention backend、`ModelRunner` 与显存 profiling、`Scheduler` 的接线 / `step` / `run_batch` / 输出、`Engine`、`ServerArgs`）、S8–S14、扩展阶段；以及 owner 部分的骨架与红色测试 |

> 手写部分的骨架、约定和红色测试见 [`OWNER_GUIDE.md`](OWNER_GUIDE.md)（推荐顺序 + 每步的测试命令）。

**测试与实验全部归 agent**，包括 owner 的 Stage：
- 所有测试用例：单元测试、集成测试、HF parity、回归测试、fuzz。S7 的单元测试由 agent **先写（红色）**，owner 对着红灯实现。
- 所有实验与 benchmark：脚本、运行、结果报告（见文末"实验计划"）。
- 对 owner 代码的 review。agent 不实现 owner 文件里的函数体（发现 bug 时写一个失败的测试交给 owner）；测试需要的参考实现只能放在 `tests/utils/`，且不能是 owner 代码的替身。
- owner 的职责：写上表的核心算法；review 接口（`base_prefix_cache.py`、allocator、`Req` 字段）；读实验结论。

## 当前状态（2027-01-01）

| Stage | 状态 |
|---|---|
| S0 | ✅ 2026-12-06 |
| S1 | ✅ agent：Qwen3 前向、权重加载、朴素（重算）生成；bf16 prefill logits 与 HF 逐位一致，fp32 greedy 与 HF `generate` 逐 token 一致 |
| S2 | ✅ agent 部分：`SamplingParams` / `Sampler` / `Req` / attention backend 的 KV 路径（用测试用 fake pool 验证）；`MHATokenToKVPool` 归 owner（S5） |
| S3 | ✅ agent：HTTP 服务（`/generate`、`/v1/completions`、`/v1/chat/completions`，流式、并发、断连 abort），`python -m zsgl` |
| S4 | ✅ 2026-12：owner 写调度核心，agent 写 `ForwardBatch`、`ModelRunner`、`Engine` 和 `benchmark/offline/bench.py`；`ServerArgs.engine` 默认改为 `scheduler` |
| S5 | ✅ 2026-12：owner 写内存池、allocator、`ChunkCache`，agent 写显存 profiling |
| S6 | ✅ 2027-01-01 owner：chunked prefill |
| S7a / S7b | ✅ 2026-12 owner：radix tree 与胶水 |
| S8 | ✅ 2027-01-01 agent：FlashInfer 后端与后端注册表，完整 benchmark 5849.8 tok/s（约 10 倍）；FlashAttention、TRT-LLM 后端未做 |
| S9 | ✅ 2027-01-01 agent：decode CUDA graph，单请求 decode 快 3.2 倍，完整 benchmark 7409.0 tok/s |
| S10–S14 | ⏳ 下一步是 S10（overlap scheduling） |

当前 `pytest -q`：全部通过，owner 红色测试已进入默认运行和 CI。这些测试写好时曾用一份没有提交的参考实现验证过（全部通过），并做过变异测试，详见 `OWNER_GUIDE.md`。学习笔记和交互式代码浏览器（`sglang-omni-learning/`）只放在 `explorer-standalone` 分支，引擎分支不包含它们。

## 命名与目录约定：向 SGLang 看齐

zero-sglang 的包名为 `zsgl`，源码在 `python/zsgl/`。目录按 **SGLang `srt/` 的结构**划分，类名优先用 SGLang 的名字；只有 SGLang 的抽象对最小实现来说过重时，才退回 mini-sglang 的简化版（并在 docstring 里注明对应的 SGLang 类）。

| 概念 | zero-sglang（建议） | SGLang upstream | mini-sglang |
|---|---|---|---|
| 请求状态 | `zsgl/managers/schedule_batch.py::Req` | `srt/managers/schedule_batch.py::Req` | `minisgl/core.py::Req` |
| 调度层 batch | `zsgl/managers/schedule_batch.py::ScheduleBatch` | `srt/managers/schedule_batch.py::ScheduleBatch` | `minisgl/core.py::Batch` |
| 模型层 batch（GPU 张量） | `zsgl/model_executor/forward_batch_info.py::ForwardBatch`, `ForwardMode` | `srt/model_executor/forward_batch_info.py::ForwardBatch` | `minisgl/core.py::Batch` + `Context` |
| 采样参数 | `zsgl/sampling/sampling_params.py::SamplingParams` | `srt/sampling/sampling_params.py::SamplingParams` | `minisgl/core.py::SamplingParams` |
| 采样 | `zsgl/layers/sampler.py::Sampler` | `srt/layers/sampler.py::Sampler` | `minisgl/engine/sample.py::Sampler` |
| req → token slot 表 | `zsgl/mem_cache/memory_pool.py::ReqToTokenPool` | `srt/mem_cache/memory_pool.py::ReqToTokenPool` | `minisgl/scheduler/table.py::TableManager` + `page_table` |
| KV 存储 | `zsgl/mem_cache/memory_pool.py::MHATokenToKVPool` | `srt/mem_cache/memory_pool.py::MHATokenToKVPool` | `minisgl/kvcache/mha_pool.py::MHAKVCache` |
| KV slot 分配器 | `zsgl/mem_cache/allocator.py::TokenToKVPoolAllocator`, `PagedTokenToKVPoolAllocator` | `srt/mem_cache/allocator/token.py`, `srt/mem_cache/allocator/paged.py` | `minisgl/scheduler/cache.py::CacheManager` |
| 前缀缓存 | `zsgl/mem_cache/radix_cache.py::RadixCache`, `TreeNode` | `srt/mem_cache/radix_cache.py::RadixCache`, `TreeNode` | `minisgl/kvcache/radix_cache.py::RadixPrefixCache` |
| 前缀缓存接口 | `zsgl/mem_cache/base_prefix_cache.py::BasePrefixCache` | `srt/mem_cache/base_prefix_cache.py` | `minisgl/kvcache/base.py` |
| 调度器 | `zsgl/managers/scheduler.py::Scheduler` | `srt/managers/scheduler.py::Scheduler` | `minisgl/scheduler/scheduler.py` |
| prefill 接入 | `zsgl/managers/schedule_policy.py::PrefillAdder` | `srt/managers/schedule_policy.py::PrefillAdder` | `minisgl/scheduler/prefill.py::PrefillAdder` |
| 模型执行 | `zsgl/model_executor/model_runner.py::ModelRunner` | `srt/model_executor/model_runner.py::ModelRunner`（外层 `srt/managers/tp_worker.py::TpModelWorker`） | `minisgl/engine/engine.py::Engine` |
| Attention 后端 | `zsgl/layers/attention/base_attn_backend.py::AttentionBackend` | `srt/layers/attention/base_attn_backend.py::AttentionBackend` | `minisgl/attention/base.py::BaseAttnBackend` |
| Attention layer | `zsgl/layers/radix_attention.py::RadixAttention` | `srt/layers/radix_attention.py::RadixAttention` | `minisgl/layers/attention.py` |
| CUDA graph | `zsgl/model_executor/cuda_graph_runner.py::CudaGraphRunner` | `srt/model_executor/runner/decode_cuda_graph_runner.py::DecodeCudaGraphRunner` | `minisgl/engine/graph.py::GraphRunner` |
| HTTP | `zsgl/entrypoints/http_server.py` | `srt/entrypoints/http_server.py`, `srt/entrypoints/openai/serving_chat.py` | `minisgl/server/api_server.py` |
| 分词 / 反分词进程 | `zsgl/managers/tokenizer_manager.py`, `detokenizer_manager.py` | `srt/managers/tokenizer_manager.py`, `srt/managers/detokenizer_manager.py` | `minisgl/tokenizer/*.py` |
| 进程间消息 | `zsgl/managers/io_struct.py` | `srt/managers/io_struct.py` | `minisgl/message/*.py` |
| 启动参数 | `zsgl/server_args.py::ServerArgs` | `srt/server_args.py::ServerArgs` | `minisgl/server/args.py` |

**注意**：SGLang 的 `ScheduleBatch` / `Scheduler` 文件都有数千行，夹杂 speculative、disaggregation、mamba 等分支。读 upstream 时只盯本 Stage 列出的方法名，不要试图通读。

---

## 功能差距表（mini-sglang → zero-sglang）

以下清单来自 mini-sglang 源码本身（约 8.6k 行 Python + 少量 CUDA/C++）。

| mini-sglang 功能 | mini-sglang 文件 | zero-sglang 状态 | Stage |
|---|---|---|---|
| 核心数据结构 `SamplingParams` / `Req` / `Batch` / `Context` | `core.py` | missing | S2, S4 |
| 模型层：Linear（含 TP 切分）、RMSNorm、Embedding / LM head、RoPE、SiLU-gate | `layers/linear.py`, `layers/norm.py`, `layers/embedding.py`, `layers/rotary.py`, `layers/activation.py`, `layers/base.py` | missing | S1 |
| Attention layer（调用后端） | `layers/attention.py` | missing | S1, S4 |
| 模型：Qwen3 | `models/qwen3.py`, `models/utils.py`, `models/config.py`, `models/base.py`, `models/register.py` | missing | S1 |
| 模型：Llama / Qwen2 / Mistral | `models/llama.py`, `models/qwen2.py`, `models/mistral.py` | missing | S14 |
| 模型：Qwen3-MoE + Fused MoE（Triton） | `models/qwen3_moe.py`, `layers/moe.py`, `moe/fused.py`, `moe/base.py`, `kernel/triton/fused_moe.py`, `kernel/moe_impl.py` | missing | S14 |
| HF safetensors 权重加载（合并 qkv / gate_up、TP 分片、expert stack） | `models/weight.py`, `utils/hf.py` | missing | S1, S12, S14 |
| Dummy weight（测试用） | `server/args.py --dummy-weight`, `engine/engine.py` | missing | S1 |
| Sampler：greedy / temperature / top-k / top-p（FlashInfer sampling） | `engine/sample.py` | missing | S2 |
| Engine：模型 + KV pool + attention backend + 显存估算 | `engine/engine.py`, `engine/config.py` | missing | S4, S5 |
| KV Cache pool（MHA，按层 K/V） | `kvcache/mha_pool.py`, `kvcache/base.py` | missing | S2, S4 |
| Page table / req slot 管理 | `scheduler/table.py`, `scheduler/cache.py` | missing | S4, S5 |
| Paged KV Cache（`--page-size`, `--num-pages`, `--memory-ratio`） | `scheduler/cache.py`, `engine/engine.py::_determine_num_pages` | missing | S5 |
| Naive cache manager（`--cache naive`） | `kvcache/naive_cache.py` | missing | S5 |
| Radix prefix cache（match / insert / lock / LRU evict） | `kvcache/radix_cache.py`, `kernel/radix.py`, `kernel/csrc/src/radix.cpp` | missing | S7, S13 |
| Scheduler 主循环 + Continuous Batching（prefill 优先，否则 decode） | `scheduler/scheduler.py`, `scheduler/prefill.py`, `scheduler/decode.py` | missing | S4 |
| Chunked Prefill（`--max-prefill-length`） | `scheduler/prefill.py`（`ChunkedReq`, `PrefillAdder`） | missing | S6 |
| Overlap Scheduling（`MINISGL_DISABLE_OVERLAP_SCHEDULING`） | `scheduler/scheduler.py::overlap_loop`, `engine/engine.py` | missing | S10 |
| CUDA Graph capture / replay（`--cuda-graph-max-bs`） | `engine/graph.py`, `attention/utils.py` | missing | S9 |
| Attention 后端接口 + Hybrid（prefill/decode 分别选后端） | `attention/base.py`, `attention/__init__.py` | missing | S4, S8 |
| FlashInfer 后端（`fi`） | `attention/fi.py` | missing | S8 |
| FlashAttention 3 后端（`fa`，sgl_kernel） | `attention/fa.py` | missing | S8 |
| TensorRT-LLM fmha 后端（`trtllm`） | `attention/trtllm.py` | missing | S8 |
| KV store / indexing 自定义 CUDA kernel（tvm-ffi JIT） | `kernel/store.py`, `kernel/csrc/jit/store.cu`, `kernel/index.py`, `kernel/csrc/jit/index.cu`, `kernel/utils.py` | missing | S13 |
| Tensor Parallelism（all-reduce / all-gather，torch.distributed 或 PyNCCL） | `distributed/impl.py`, `distributed/info.py`, `kernel/pynccl.py`, `kernel/csrc/src/pynccl.cu` | missing | S12, S13 |
| 多 rank 消息广播、rank 0 收发 | `scheduler/io.py` | missing | S11, S12 |
| 进程间消息与序列化（ZMQ + msgpack） | `message/*.py`, `utils/mp.py` | missing | S11 |
| Tokenizer / Detokenizer worker（可多 tokenizer，增量 detokenize） | `tokenizer/server.py`, `tokenizer/tokenize.py`, `tokenizer/detokenize.py` | missing | S11 |
| 进程启动编排 | `server/launch.py`, `__main__.py` | missing | S11 |
| API server：`/generate`, `/v1/chat/completions`（stream / non-stream）, `/v1/models`，断连 abort | `server/api_server.py` | missing | S3, S11 |
| CLI 参数 | `server/args.py`, `engine/config.py`, `scheduler/config.py` | missing | S3, S11 |
| Interactive shell（`--shell`, `/reset`） | `server/api_server.py::shell`, `shell.py` | missing | S11 |
| 离线 Python API `LLM.generate` | `llm/llm.py` | missing | S4 |
| 环境变量配置 | `env.py` | missing | S10 |
| Benchmark：离线吞吐、在线 batch / trace replay、kernel perf | `benchmark/offline/bench.py`, `benchmark/offline/bench_wildchat.py`, `benchmark/online/bench_simple.py`, `benchmark/online/bench_qwen.py`, `benchmark/client.py`, `benchmark/perf.py` | missing | S4, S11, S13 |
| 测试：cache 分配/驱逐、scheduler、kernel、通信、序列化 | `tests/core/*`, `tests/kernel/*`, `tests/misc/test_serialize.py` | missing | 各 Stage |
| 学习资料 / 代码浏览器 | — | done（sglang-omni 方向，非 mini-sglang 功能） | — |

**mini-sglang 没有、但 zero-to-sglang 讲到的内容**：Speculative Decoding（`z2s/part2/第10章`）、量化、HiCache、DP Attention / EP / PP、PD 分离（`z2s/part3`）。放在文末"扩展阶段"，不计入主线。

---

## 三周计划

日历从 2026-12-07（周一）开始。owner 只写 radix tree（S7a / S7c）；其余全部由 agent 写，owner 负责 review 接口。

```text
W1 12/07–12/13
  🤖 D1     S0 骨架 + base_prefix_cache.py 接口 + FakeAllocator + S7a 红色测试（最高优先级，解锁 owner）
  🤖 D1–D2  S1 Qwen3 forward（HF parity）           🤖 D2–D5  S3 HTTP server（对 StubEngine）
  🤖 D3     S2 KV cache + sampler                   🤖 D2–D5  S4 scheduler（D2 起用 dummy model 在 CPU 上开发，D3 后接真模型）
  🤖 D5–D6  S5 paged KV + 显存                      🤖 D6–D7  S6 chunked prefill（可能滑到 W2 Mon–Tue）
  👤 D1     读 z2s 第 8 章 + upstream radix_cache.py / base_prefix_cache.py
  👤 D2–D5  S7a：page_size=1 的 match / insert / split / lock / evict，让红色测试变绿
  👤 D6–D7  S7a：page_size>1 + checkpoint + fuzz 全绿；review S4/S5 中与 radix 相关的接口（PrefillAdder、allocator.free、Req 字段）
W2 12/14–12/20
  🤖+👤     S7b 集成：radix 接入 scheduler / memory pool，GPU 端到端；owner 只修树本身的 bug，胶水由 agent 写
  🤖        修 S1–S6 遗留问题；实验 X1（radix ablation）；W2 后半提前开始 S8、S11
  👤        W2 后半：S7c-1 page_size>1 端到端；开始读 upstream scheduler.py / schedule_policy.py
  ★ Part A 完成（周日）
W3 12/21–12/27
  🤖        S8 → S9 → S10；S11 → S12；实验 X2、X3、X4
  👤        读 upstream radix_cache.py、scheduler.py、unified_radix_cache.py（HiCache）；搭 SGLang dev env；
            选定第一个 mem_cache / radix 方向的 contribution；可选 S7c-2 / S7c-3
之后       S13、S14、扩展阶段 E1–E4（🤖，可选）
```

| 周 | 👤 owner | 🤖 agent | 周末验收点 |
|---|---|---|---|
| W1 | S7a 独立 radix tree：红色测试全绿（含 page_size=4、checkpoint、fuzz） | S0（Day 1 先交付 S7 接口 + 红色测试）、S1、S2、S3、S4、S5、S6；所有测试；review owner 代码 | 引擎单请求与 32 请求 batch 输出与 HF 一致；`python -m zsgl` 可服务；S7a 测试全绿 |
| W2 | S7b 结对 debug；S7c-1；读 upstream scheduler | S7b 胶水与端到端测试；补完 S6；实验 X1；提前开始 S8 / S11 | **Part A 完成**：radix 开 / 关输出一致，共享前缀 prefill token 下降 ≥ 90%，无 KV 泄漏 |
| W3 | 读 upstream radix / scheduler / HiCache；SGLang dev env；选第一个 contribution；可选 S7c-2 / S7c-3 | S8–S12；实验 X2–X4 | Part B 主体合入；`benchmark/results/` 下有 X1–X4 报告 |
| 之后 | SGLang 贡献 | S13、S14、扩展阶段 | 对齐 mini-sglang 的完成判定 |

### 哪里偏紧（实话）

- **W1 的 agent 链路是串行的**：S1 → S2 → S4 → S5 → S6 有真实依赖。agent 写代码快，但 GPU 上的 HF 对齐、batch 等价性调试不会因为写得快而变短。S4 可以提前用 dummy model 在 CPU 上开发来并行，但 **S6 大概率滑到 W2 周一–周二**；这不影响 S7b（S7b 只在最后补 S6 的 checkpoint 调用点）。
- **接口漂移是最大的集成风险**：owner 对着 `base_prefix_cache.py` / `FakeAllocator` / `ReqLike` 写树，agent 对着同一份接口写 S4/S5。若 agent 在 S4/S5 里悄悄改了 `Req` 字段或 allocator 语义，W2 的集成成本会翻倍。规则：**这三个接口只能通过单独的 PR 修改，且必须同时更新红色测试和 owner 的实现**。
- **owner 不写 S1–S6，学到的 scheduler / memory pool 细节会少**：补救是 W1 末 review S4/S5 中与 radix 相关的部分、W2 后半读 upstream scheduler。这也是为什么第一个 SGLang contribution 建议放在 mem_cache / radix 方向，而不是 scheduler。
- **W3 的 review 带宽仍然有限**：五个 agent Stage + 实验同周落地，owner 同时还要读 upstream。建议 owner 只 review 接口和实验结论，代码细节由 agent 交叉 review；S10（overlap）和 S12（TP）仍有约 50% 概率滑到第 4 周，不要未经 review 合入。
- **硬件**：S8 在 RTX 5090（SM120）上的后端可用性需要实测；S12 的 TP=2 在异构双卡（5090 + 4060 Laptop 8GB）上只验证正确性。
- **W3 跨圣诞节**（12/24–12/25）。
- 结论：**S7a 在 W1 内完成很有把握（纯 CPU、红色测试驱动、规模约 300–500 行）；Part A 在 W2 末完成的把握较大，主要风险在接口漂移；Part B 的 S8/S9/S11 三周内可完成，S10/S12 可能滑到第 4 周。**

---

## 依赖关系总览

```text
Part A（最小 SGLang）                               Part B（对齐 mini-sglang）
S0🤖 ─┬─ S1🤖 ─ S2🤖 ─┬─ S3🤖（W1 对 StubEngine）
      │              └─ S4🤖 ─ S5🤖 ───────┐
      │                   │     ├──────── S6🤖（W1 末 / W2 初）
      │                   │     └──────── S8🤖 ─ S9🤖 ─ S10🤖
      └─ S7a👤（Day 1 起，只依赖 S0 的接口 + 红色测试）
                          S4 + S5 + S7a ─ S7b🤖（W2 集成）
                          S3 + S4 ─────── S11🤖 ─ S12🤖
                                          S8 + S7 + S12 ─ S13🤖（W3 之后）
                                          S1 + S12 + S8 ─ S14🤖（W3 之后）
```

---

# Part A — 最小 SGLang（S0–S5 + S7）

Part A 中 owner 只写 S7a（radix tree），其余由 agent 完成。完成 Part A 后，zero-sglang 是一个**单卡、单进程、torch 参考 attention、带 continuous batching + paged KV + radix cache + HTTP 服务**的最小 SGLang。它对应 SGLang 里 `Scheduler` / `ScheduleBatch` / `ReqToTokenPool` / `RadixCache` / `ModelRunner` 这条主干。

### Stage 0 — 项目骨架、测试基线、S7 接口 🤖 agent · W1 Day 1 ✅

- [x] 完成（2026-12-06）

**目标**：让代码可安装、可 import，给后续每个阶段一条固定的测试命令；Day 1 交付 S7 接口和红色测试，解锁 owner。

**已交付**
- [x] `pyproject.toml`（`package-dir = {"" = "python"}`；依赖分组 `model`、`serve`、`gpu`、`dev`；`torch>=2.8,<2.10`、`transformers>=4.56,<=4.57.3` 跟 mini-sglang 一致）。用 `uv pip install --torch-backend auto` 安装，uv 会按驱动选 CUDA 构建；本机装到 `torch 2.9.1+cu130`，能识别 RTX 5090 和 4060
- [x] 按"命名与目录约定"建包：`python/zsgl/{managers,mem_cache,model_executor,layers,layers/attention,sampling,models,model_loader,configs,entrypoints,entrypoints/openai,utils}`
- [x] `python/zsgl/utils/logger.py`、`python/zsgl/utils/registry.py`；`python -m zsgl` 占位入口（S3 前返回 1）
- [x] `python/zsgl/engine_protocol.py`：`EngineProtocol`（`add_request` / `step` / `abort` / `has_unfinished`）、`GenerateRequest`、`StepOutput`。原计划放 S2，提前到 S0，让 S3 从 D2 起就能对着它开发；`tests/utils/stub_engine.py::StubEngine` 是确定性的实现
- [x] `tests/conftest.py`：`gpu` / `multigpu` / `model` marker 缺硬件或缺模型时自动 skip；`radix` marker 默认 skip（`--run-radix` 或 `ZSGL_RUN_RADIX=1` 开启）；`qwen3_path` fixture（默认 `~/models/Qwen3-0.6B`，`ZSGL_TEST_MODEL` 可覆盖）
- [x] `tests/utils/hf_reference.py`：HF-parity harness（`hf_greedy`、`hf_logits`、`encode`、`assert_same_tokens`、`assert_close_logits`），后续所有一致性测试共用
- [x] ruff（lint + format，行宽 100）+ pre-commit；`.github/workflows/ci.yml` 装 CPU 版 torch，跑 ruff 和 `pytest -m "not gpu and not multigpu and not model"`
- [x] `.gitignore`（Python / venv / cache / `benchmark/results/raw/`；explorer 自己的 node 条目保持不变）
- [x] **S7 接口与红色测试**：`zsgl/mem_cache/base_prefix_cache.py`（完整接口）、`zsgl/mem_cache/radix_cache.py`（骨架，方法体全是 `NotImplementedError`）、`tests/mem_cache/fake_allocator.py`（严格的 allocator，double free 立即失败）、`tests/mem_cache/test_radix_cache.py`（38 个测试，覆盖下文 S7 清单）、`tests/mem_cache/README.md`
- [x] `benchmark/experiments/`、`benchmark/results/README.md` 骨架（见实验计划）

**验收结果**
```bash
uv venv --python 3.12 && uv pip install --torch-backend auto -e ".[dev,model]"
pytest -q -m "not gpu and not multigpu and not model"   # 32 passed, 33 skipped（radix）
pytest -q tests/mem_cache --run-radix                   # 33 failed, 5 passed：红，符合预期（5 个是 FakeAllocator 测试）
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 pytest -q tests/models   # 4 passed（HF harness，在 4060 上）
```
- 红色测试用一个不入库的参考实现验证过：38/38 通过；另外做了 4 个变异（驱逐时忽略锁、不分裂节点、不释放重复 indices、锁计数写错），每个都会让 1–6 个测试失败。
- 干净的纯 CPU venv 里按 CI 流程跑：ruff 通过，CPU 测试通过。
- 跑测试时 RTX 5090 被一个已运行 3 小时的 `sglang::scheduler` 进程占满（31.7 GB），默认设备（cuda:0 = 5090）上的 GPU 测试会 OOM，所以 GPU 测试在 4060 上跑。注意编号：`nvidia-smi` 按 PCI 顺序（0 = 4060，1 = 5090），CUDA 默认 fastest-first（cuda:0 = 5090）。

**参考**：mini-sglang `pyproject.toml`、`utils/logger.py`、`utils/registry.py`；zero_vllm `ROADMAP.md` M0；SGLang `.pre-commit-config.yaml`。

**依赖**：无。

---

### Stage 1 — 第一个 200 行：Qwen3 前向与朴素生成 🤖 agent · W1 D1–D2

- [x] 完成（2026-12-09）。注：bf16 下 decode 用的融合 qkv / gate_up GEMM 会选到和 HF 分开投影时不同的 cuBLAS kernel，长 greedy 会合理地漂移，所以"逐 token 一致"的验收在 fp32 下做；bf16 检查 prefill logits（逐位一致）以及 teacher-forced 的 decode logits 容差

**目标**：手写 Qwen3 的完整前向，用"每步重算全部历史"的朴素循环生成文本，输出与 HF 一致。对应 z2s 第 3 章。

**要做**
- [ ] `zsgl/configs/model_config.py`：从 HF `config.json` 解析（hidden、heads、kv_heads、head_dim、rope_theta、tie_word_embeddings）
- [ ] `zsgl/layers/`：`vocab_parallel_embedding.py`（Embedding + `ParallelLMHead`，支持 tied weight；此阶段不切分）、`layernorm.py`（`RMSNorm`）、`rotary_embedding.py`、`activation.py`（`SiluAndMul`）、`linear.py`（`QKVParallelLinear`、`MergedColumnParallelLinear`、`RowParallelLinear`，先不做 TP，但保留合并投影接口）
- [ ] `zsgl/layers/radix_attention.py::RadixAttention`：此阶段内部直接用 `scaled_dot_product_attention` + causal mask
- [ ] `zsgl/models/qwen3.py`：`Qwen3ForCausalLM`，q_norm / k_norm、GQA
- [ ] `zsgl/model_loader/weight_utils.py`：safetensors 加载，`q/k/v_proj → qkv_proj`、`gate/up_proj → gate_up_proj`；dummy weight
- [ ] `examples/naive_generate.py`

**测试**：`tests/models/test_qwen3_forward.py`、`test_qwen3_generate.py`、`tests/layers/test_rotary.py`、`test_layernorm.py`。

**参考**
- mini-sglang：`minisgl/models/qwen3.py`, `models/utils.py`, `models/config.py`, `models/weight.py`, `layers/*.py`
- SGLang：`srt/models/qwen3.py`（`Qwen3ForCausalLM`, `Qwen3Attention`）、`srt/layers/linear.py`（`QKVParallelLinear`, `MergedColumnParallelLinear`, `RowParallelLinear`）、`srt/layers/layernorm.py::RMSNorm`、`srt/layers/rotary_embedding/base.py`、`srt/layers/vocab_parallel_embedding.py`、`srt/layers/activation.py::SiluAndMul`、`srt/model_loader/weight_utils.py`、`srt/configs/model_config.py`
- z2s：`part2/第3章_前向与生成.md`, `part2/第3章_前向与生成_代码.md`；`part1/第1章_LLM入门.md`, `part1/第2章_推理入门.md`

**验收**
- [ ] Qwen3-0.6B，bf16，同一 prompt 的 logits 与 HF `max abs diff` < 2e-2（fp32 < 1e-3）
- [ ] 5 个 prompt、greedy、64 token，token 序列与 HF `generate(do_sample=False)` 完全一致
- [ ] RoPE / RMSNorm 单测（CPU）与 HF 对应模块数值对齐

**依赖**：S0。

---

### Stage 2 — KV Cache 与 Sampler：从 O(n²) 到 O(n) 🤖 agent · W1 D3

- [x] agent 部分完成（2026-12-09）；`MHATokenToKVPool` 移到 owner 的 S5。在 S4 落地之前，`EngineProtocol` 由 `managers/naive_engine.py::NaiveEngine`（重算、无 KV）实现

**目标**：prefill / decode 分开，decode 只算 1 个新 token 并复用历史 K/V；加入完整采样参数。对应 z2s 第 4 章。

**要做**
- [ ] `zsgl/sampling/sampling_params.py::SamplingParams`（temperature、top_k、top_p、max_new_tokens、ignore_eos、stop_token_ids；字段名跟 SGLang 一致）
- [ ] `zsgl/managers/schedule_batch.py::Req`（rid、origin_input_ids、output_ids、sampling_params、finished()）
- [ ] `zsgl/mem_cache/memory_pool.py::MHATokenToKVPool`：按层 `k_buffer[layer] / v_buffer[layer]`，`get_kv_buffer(layer_id)`、`set_kv_buffer(layer, loc, k, v)`；此阶段单请求、连续分配
- [ ] `RadixAttention` 改为：写新 K/V → 读历史 K/V 做 attention（torch 参考实现）
- [ ] `zsgl/layers/sampler.py::Sampler`：greedy 走 `argmax`；非 greedy 先写 torch 版 top-k/top-p
- [ ] 实现 S0 已定义的 `zsgl/engine_protocol.py::EngineProtocol`（`add_request(GenerateRequest)`、`step() -> list[StepOutput]`、`abort(rid)`、`has_unfinished()`）：S2 用单请求顺序执行实现它

**另外**：FlashInfer `sampling.*` 路径（作为 `Sampler` 的可选实现，torch 版保留作 oracle）；`tests/layers/test_sampler.py`；TPOT 小 benchmark（`benchmark/results/s2_tpot.md`）。

**参考**
- mini-sglang：`minisgl/core.py`, `kvcache/base.py`, `kvcache/mha_pool.py`, `engine/sample.py`
- SGLang：`srt/sampling/sampling_params.py::SamplingParams`、`srt/sampling/sampling_batch_info.py`、`srt/layers/sampler.py::Sampler`、`srt/mem_cache/memory_pool.py::KVCache` / `MHATokenToKVPool`（只看 `get_kv_buffer` / `set_kv_buffer`）、`srt/managers/schedule_batch.py::Req`（只看构造函数和 `check_finished`）
- z2s：`part2/第4章_KVCache优化.md`, `part2/第4章_KVCache优化_代码.md`, `part1/第4章_推理的核心数据结构入门.md`

**验收**
- [ ] greedy 输出与 S1 朴素版、HF 完全一致
- [ ] 固定 seed 下 top-k=1 等价 greedy；top-p 分布统计检验（torch vs FlashInfer）
- [ ] 生成 512 token，decode 每步耗时不随长度线性增长（写入 `benchmark/results/`）

**依赖**：S1。

---

### Stage 3 — HTTP 服务、并发与流式返回 🤖 agent · W1 D2–D5（与 S1–S2 并行）

- [x] 完成（2026-12-09）

**目标**：通过 HTTP 服务多个客户端：请求隔离、SSE 流式、断连取消。单进程（engine 在后台线程跑 `step()` 循环），多进程拆分留给 S11。对应 z2s 第 5 章。

**依赖的接口**：S0 定义的 `EngineProtocol`（`add_request` / `step` / `abort` / `has_unfinished`）。在 S2 完成前，用 S0 已交付的 `tests/utils/stub_engine.py::StubEngine`（按输入循环回显 token、可配置延迟）开发；S2 合入后切到真引擎，S4 合入后再切到 `Scheduler`（S4 必须继续实现 `EngineProtocol`）。**改接口必须先改 `engine_protocol.py` 并同步更新 StubEngine。**

**要做**
- [ ] `zsgl/entrypoints/http_server.py`（FastAPI + uvicorn）：`/generate`、`/v1/chat/completions`（`stream=true/false`）、`/v1/models`
- [ ] `zsgl/entrypoints/openai/protocol.py`：OpenAI 请求 / 响应 schema
- [ ] 按 rid 隔离：每个请求一个 `asyncio.Queue`；断连 → `abort(rid)`
- [ ] `zsgl/server_args.py::ServerArgs`：`--model-path`、`--host`、`--port`、`--dtype`；`python -m zsgl` 入口

**参考**
- mini-sglang：`minisgl/server/api_server.py`（`FrontendManager`, `stream_with_cancellation`, `abort_user`）、`server/args.py`
- SGLang：`srt/entrypoints/http_server.py`、`srt/entrypoints/openai/serving_chat.py`、`srt/server_args.py::ServerArgs`
- z2s：`part2/第5章_HTTP服务与并发*.md`；`part2/第2章_一个请求的旅程*.md`

**验收**
- [ ] `openai` client 打 `/v1/chat/completions`：stream 与 non-stream 结果一致（StubEngine 与真引擎各跑一遍）
- [ ] 并发 8 个请求互不串流
- [ ] 流式中途断开后，服务端 abort，后续请求正常

**依赖**：S0；与真引擎集成依赖 S2。

---

### Stage 4 — Continuous Batching 与 Scheduler 👤 owner（调度核心）+ 🤖 agent（模型侧与外壳）· W1 D2–D5

- [ ] 完成（agent 部分 ✅；owner 部分见 `OWNER_GUIDE.md`）

**目标**：多个请求同 batch 运行，可在任意 step 加入 / 退出。引入 `ScheduleBatch` / `ForwardBatch` / `AttentionBackend` 接口和离线 `Engine.generate`。对应 z2s 第 6 章。

**要做**
- [ ] `zsgl/managers/schedule_batch.py::ScheduleBatch`：reqs、`forward_mode`、`input_ids`、`seq_lens`、`req_pool_indices`、`out_cache_loc`；`prepare_for_extend()`、`prepare_for_decode()`、`filter_batch()`、`merge_batch()`（方法名对齐 SGLang）
- [ ] `zsgl/model_executor/forward_batch_info.py`：`ForwardMode`（EXTEND / DECODE）、`ForwardBatch.init_new(schedule_batch, model_runner)`
- [ ] `zsgl/mem_cache/memory_pool.py::ReqToTokenPool`：`req_to_token[max_reqs, max_context_len]`、`alloc()` / `free()`
- [ ] `zsgl/mem_cache/allocator.py::TokenToKVPoolAllocator`：token 粒度（page_size=1）free-list
- [ ] `zsgl/managers/schedule_policy.py::PrefillAdder`：按 token budget、空闲 req slot、空闲 KV 三种约束接入
- [ ] `zsgl/managers/scheduler.py::Scheduler`：`event_loop_normal()` = `recv_requests` → `get_next_batch_to_run()`（prefill 优先，否则 decode；内部 `get_new_batch_prefill()` / `update_running_batch()`）→ `run_batch()` → `process_batch_result()`；**保持这四个函数边界**，S6/S10 依赖它
- [ ] `zsgl/layers/attention/base_attn_backend.py::AttentionBackend`：`init_forward_metadata(forward_batch)`、`forward_extend(q, k, v, layer, forward_batch)`、`forward_decode(...)`；`torch_native_backend.py` 参考实现（逐请求循环即可）
- [ ] `zsgl/model_executor/model_runner.py::ModelRunner.forward(forward_batch)`
- [ ] `zsgl/entrypoints/engine.py::Engine.generate(prompts, sampling_params)`（离线 API，直接驱动 Scheduler）
- [ ] `Scheduler` 实现 `EngineProtocol`，S3 的 server 改用它
- [ ] **面向 `BasePrefixCache` 写**：`PrefillAdder` / `Scheduler` 只通过 S0 定义的 `base_prefix_cache.py` 接口使用前缀缓存，先挂 S5 的 `ChunkCache`（S4 阶段可用一个不共享前缀的最小实现）；`Req` 必须提供 `ReqLike` 字段（`fill_ids`、`kv_indices`、`cache_protected_len`、`last_node`、`lock`），这是 S7b 能直接替换成 `RadixCache` 的前提
- [ ] 开发顺序：D2 起先用 dummy model 在 CPU 上写 scheduler 与单测，S2 合入后接真模型

**测试**：`tests/managers/test_scheduler.py`（CPU，dummy model）、`tests/test_batch_equivalence.py`（gpu）、`benchmark/offline/bench.py`；agent 交叉 review（重点：资源是否在所有退出路径上归还）；owner review `Req` 字段与 `PrefillAdder` 中调用前缀缓存的部分。

**参考**
- mini-sglang：`minisgl/core.py`, `scheduler/scheduler.py`, `scheduler/prefill.py`, `scheduler/decode.py`, `scheduler/table.py`, `scheduler/cache.py`, `engine/engine.py`, `attention/base.py`, `llm/llm.py`, `tests/core/test_scheduler.py`
- SGLang：`srt/managers/scheduler.py`（`event_loop_normal`, `get_next_batch_to_run`, `get_new_batch_prefill`, `update_running_batch`, `run_batch`, `process_batch_result`）、`srt/managers/schedule_batch.py::ScheduleBatch`、`srt/managers/schedule_policy.py::PrefillAdder` / `SchedulePolicy`、`srt/model_executor/forward_batch_info.py::ForwardBatch`、`srt/mem_cache/memory_pool.py::ReqToTokenPool`、`srt/mem_cache/allocator/token.py::TokenToKVPoolAllocator`、`srt/model_executor/model_runner.py::ModelRunner.forward`、`srt/managers/tp_worker.py::TpModelWorker`、`srt/layers/attention/base_attn_backend.py::AttentionBackend`、`srt/layers/attention/torch_native_backend.py`、`srt/entrypoints/engine.py::Engine`
- z2s：`part2/第6章_ContinuousBatching与调度.md`, `part2/第6章_ContinuousBatching与调度_代码.md`

**验收**
- [ ] CPU：A/B/C 三请求的加入、退出顺序与 z2s 第 6 章手算例子一致；完成的请求不再被调度；结束后所有 slot 归还
- [ ] gpu：32 个不同长度 prompt 一起 `generate`（greedy），每条输出与单独生成一致
- [ ] `benchmark/offline/bench.py`（mini-sglang 设定：256 seq、输入/输出 100–1024 随机、`ignore_eos`）跑通，tok/s 记入 bench log（torch 后端，仅作基线）

**依赖**：S2。

---

### Stage 5 — Paged KV Cache 与显存管理 👤 owner（pools / allocators / ChunkCache）+ 🤖 agent（显存 profiling）· W1 D5–D6

- [ ] 完成（agent 部分 ✅；owner 部分见 `OWNER_GUIDE.md`）

**目标**：KV 按 page 分配，page 数由剩余显存推算；消除碎片带来的并发上限。对应 z2s 第 7 章。

**要做**
- [ ] `zsgl/mem_cache/allocator.py::PagedTokenToKVPoolAllocator`：`alloc_extend` / `alloc_decode` / `free`，page 对齐，`page_size > 1`
- [ ] `ModelRunner` 显存 profiling：加载模型后测剩余显存 × `--mem-fraction-static` → `max_total_num_tokens`；`--max-total-tokens` 覆盖（参数 / 属性名对齐 SGLang）
- [ ] `zsgl/mem_cache/chunk_cache.py::ChunkCache`：不做前缀复用的 `BasePrefixCache` 实现（对应 SGLang `--disable-radix-cache` / mini-sglang `--cache naive`）
- [ ] `check_integrity()`：free + used == total
- [ ] CLI：`--page-size`、`--mem-fraction-static`、`--max-total-tokens`、`--max-running-requests`、`--context-length`

**测试**：移植 mini-sglang `tests/core/test_cache_allocate.py` 场景到 `tests/mem_cache/test_allocator.py`；`PagedTokenToKVPoolAllocator` 必须满足 S0 的 `AllocatorLike`（`page_size`、`free(indices)`），并与 `FakeAllocator` 跑同一组契约测试。

**参考**
- mini-sglang：`minisgl/scheduler/cache.py`, `kvcache/naive_cache.py`, `kvcache/__init__.py`, `engine/engine.py::_determine_num_pages`, `tests/core/test_cache_allocate.py`
- SGLang：`srt/mem_cache/allocator/paged.py::PagedTokenToKVPoolAllocator`、`srt/mem_cache/allocator/base.py`、`srt/mem_cache/base_prefix_cache.py`、`srt/model_executor/model_runner.py`（`max_total_num_tokens` 的计算）、`srt/arg_groups/memory_hook.py`（`mem_fraction_static` 的推导；SGLang 的参数定义现已拆到 `srt/arg_groups/`）
- z2s：`part2/第7章_PagedKVCache与显存管理.md`

**验收**
- [ ] 分配始终 page 对齐、连续分配不重叠、page→token 展开正确、`check_integrity` 通过
- [ ] page_size ∈ {1, 16, 64} 时 S4 的 batch 等价性测试全部通过
- [ ] 5090 上 Qwen3-0.6B 启动日志打印 KV token 数与显存占用；`max_running_requests=256` 时 bench.py 不 OOM

**依赖**：S4。

---

### Stage 7 — RadixAttention 与 Prefix Cache 👤 owner（7a、7c）+ 🤖 agent（7b、测试、review）· W1 Day 1 起

- [ ] 完成

> 这是 owner **唯一亲手写**的 Stage，也是整个项目最核心的数据结构。为了让它 **day 1 就能开工、不等 S4/S5**，S7 拆成三步：
> - **7a（👤 owner，W1）**：独立的 `RadixCache`，只依赖 token-id 列表、KV index 张量和一个 fake allocator，用 agent 先写好的**红色测试**驱动开发。
> - **7b（🤖 agent + owner 结对，W2）**：S4/S5 就绪后，把 `RadixCache` 接进 scheduler / memory pool。
> - **7c（👤 owner，W2–W3，stretch）**：page_size>1 端到端、eviction policy 变体、HiCache 读穿。

**目标**：用 radix tree 管理 KV，跨请求复用共享前缀，按策略（默认 LRU）驱逐未锁定的叶子。对应 z2s 第 8 章。

#### 7a 接口规格（agent 在 W1 Day 1 写好骨架，owner 实现）

文件与类名对齐 upstream `srt/mem_cache/radix_cache.py` 与 `srt/mem_cache/base_prefix_cache.py`，但去掉 mamba / SWA / HiCache / KV events / bigram（EAGLE）等分支，只保留纯 KV 前缀缓存需要的部分。

**`zsgl/mem_cache/base_prefix_cache.py`（🤖 agent，Day 1，S4/S5 也依赖它）**

```python
@dataclass
class MatchPrefixParams:      key: RadixKey
@dataclass
class InsertParams:           key: RadixKey; value: torch.Tensor | None = None; priority: int = 0
@dataclass
class EvictParams:            num_tokens: int = 0
@dataclass
class InsertResult:           prefix_len: int; last_device_node: Any = None   # prefix_len = 树里已存在的长度
@dataclass
class EvictResult:            num_tokens_evicted: int = 0
@dataclass
class IncLockRefResult:       delta: int = 0      # evictable_size 的变化量（≤ 0）
@dataclass
class DecLockRefResult:       delta: int = 0      # ≥ 0
class MatchResult(NamedTuple):
    device_prefix_len: int
    last_device_node: Any
    # upstream 还有 last_host_node / best_match_node / host_hit_length（HiCache 用）；7c-3 时再加

class AllocatorLike(Protocol):          # S5 的 PagedTokenToKVPoolAllocator 必须满足
    page_size: int
    def free(self, free_index: torch.Tensor) -> None: ...

class ReqLike(Protocol):                # S4 的 Req 必须提供这些字段（名字取自 upstream Req / req.kv）
    fill_ids: list[int]                 # prompt + 已生成 token
    kv_indices: torch.Tensor            # 该请求在 req_to_token 中的一行（int64），长度 ≥ len(fill_ids)
    cache_protected_len: int            # 前缀中归树所有、请求不负责释放的长度
    last_node: Any
    lock: Any

class BasePrefixCache(ABC):
    def reset(self) -> None
    def match_prefix(self, params: MatchPrefixParams) -> MatchResult
    def insert(self, params: InsertParams) -> InsertResult
    def evict(self, params: EvictParams) -> EvictResult
    def inc_lock_ref(self, node) -> IncLockRefResult
    def dec_lock_ref(self, node) -> DecLockRefResult
    def evictable_size(self) -> int
    def protected_size(self) -> int
    def total_size(self) -> int
    def path_device_indices(self, node) -> torch.Tensor   # root→node 路径上的 KV indices 拼接
    def checkpoint(self, req: ReqLike, *, up_to: int) -> None
```

S5 的 `ChunkCache`（不共享前缀）也实现这个接口，所以 S4/S5 从一开始就面向 `BasePrefixCache` 写，7b 只是换实现。

**`zsgl/mem_cache/radix_cache.py`（👤 owner）**

| 成员 | 语义（与 upstream 一致） |
|---|---|
| `RadixKey(token_ids: list[int], extra_key: str \| None = None)` | `__len__`、切片 `__getitem__`、`page_aligned(page_size)`（截到 page 整数倍）、`child_key(page_size)`（page_size=1 取首 token，否则取首个 page 的 tuple） |
| `TreeNode` | `children: dict`、`parent`、`key: RadixKey`、`value: Tensor \| None`（KV indices，int64）、`lock_ref`、`last_access_time`、`creation_time`、`hit_count`、`priority`、`id`；`evicted` 属性（`value is None`）；`__lt__` 按 `last_access_time` |
| `RadixCache(allocator: AllocatorLike \| None, page_size=1, eviction_policy="lru", disable=False)` | 另有 `RadixCache.create_simulated(mock_allocator=None, page_size=1)`（同 upstream 的测试用构造） |
| `match_prefix` | key 先 `page_aligned`；最长前缀匹配；**匹配终点落在某节点中间时分裂该节点**；刷新路径上的 `last_access_time`；`disable` 或空 key 返回 `(0, root)` |
| `insert` | key 先 `page_aligned`，`value` 截到同长度；`value=None` 时用 token id 本身作 value（upstream 的测试兜底）；返回 `prefix_len` = 已在树里的长度——**调用方负责把 `value[:prefix_len]` 中的重复 indices 还给 allocator** |
| `evict(EvictParams(num_tokens))` | 只从 `lock_ref == 0` 的叶子里按策略优先级出堆；`allocator.free(node.value)`；删叶子后父节点若变成无锁叶子则入堆；返回实际驱逐数（可能 < 请求数） |
| `inc_lock_ref(node)` / `dec_lock_ref(node)` | 从 node 一直走到 root：`lock_ref` 0→1 时该节点长度从 evictable 移到 protected，1→0 反之；返回 delta；`dec` 到负数要断言失败 |
| `evictable_size()` / `protected_size()` / `total_size()` | 不变式：`evictable + protected == total` |
| `checkpoint(req, *, up_to)` | 对应旧 API `cache_unfinished_req`（以及 `cache_finished_req` 的前半段）：把 `req.fill_ids[:up_to]`（page 对齐）连同 `req.kv_indices` 插入树；对 `[cache_protected_len, prefix_len)` 中与树重复的 indices 调 `allocator.free`；重新 `match_prefix` 拿到新的 last node，把树里的 indices 写回 `req.kv_indices`；更新 `req.cache_protected_len`；`dec_lock_ref(旧 last_node)` → `inc_lock_ref(新 last_node)` |
| `pretty_print()` | 调试用 |

**旧 API 与 upstream 新 API 的对应**（读 SGLang 时会遇到两套名字）：

| 旧名（SGLang 早期 / 多数博客） | 当前 upstream | zero-sglang |
|---|---|---|
| `cache_unfinished_req(req)` | `RadixCache.checkpoint(req, up_to=...)` | `RadixCache.checkpoint`（👤） |
| `cache_finished_req(req)` | `mem_cache/common.py::release_kv_cache(req, tree_cache, checkpoint=True)`：先 `checkpoint`，再 `free_kv_row` 释放未进树的尾部（page_size>1 时的残页）、`unlock` | `zsgl/mem_cache/common.py::release_kv_cache`（🤖 7b 写的胶水） |
| 请求级生命周期 | `BasePrefixCache.finish(handle, outcome)` | 不需要（没有异步 prefetch） |
| 驱逐策略 | `mem_cache/evict_policy.py::EvictionStrategy.get_priority(node)` | 7a 先硬编码 LRU；7c-2 抽出策略 |

#### 7a 红色测试清单（🤖 agent，W1 Day 1–2 先写完，owner 对着红灯写代码）

> **已在 S0 交付**：`tests/mem_cache/test_radix_cache.py`（38 个测试，当时默认 skip，现已默认运行）。运行：`pytest -q tests/mem_cache -m radix`（或 `ZSGL_RUN_RADIX=1`）。建议顺序和规则见 `tests/mem_cache/README.md`。S7a 完成后删掉 `tests/conftest.py` 中的 radix 门控，让它进入默认测试和 CI。

`tests/mem_cache/fake_allocator.py`：`FakeAllocator(size, page_size)`，`alloc(n) -> Tensor`、`free(indices)`；记录所有被 free 的 index，**重复 free 或 free 未分配的 index 立即断言失败**；`num_free()`。

`tests/mem_cache/test_radix_cache.py`（全部 CPU、毫秒级）：

- [ ] **基础匹配**：空树 match → `(0, root)`；insert `[1,2,3,4]` 后 match `[1,2,3,4,5]` → 4，match `[9]` → 0；`path_device_indices` 等于插入的 value
- [ ] **节点分裂**：insert `[1,2,3,4]` 后 match `[1,2]` → 2，且原节点被分裂成 `[1,2]`→`[3,4]` 两段，value 跟着正确切分；再 match `[1,2,3,4]` 仍为 4
- [ ] **分支**：insert `[1,2,3]`、`[1,2,4]`、`[1,5]` → 结构与 z2s 图 8-2～8-4 一致；`insert` 返回的 `prefix_len` 分别为 0、2、1
- [ ] **重复插入**：同一 key 插两次，第二次 `prefix_len == len(key)`，`total_size` 不变
- [ ] **计数统计**：每步后 `evictable + protected == total`；`inc_lock_ref` 后 protected 增加整条路径长度、delta 为负；`dec_lock_ref` 恢复；嵌套加锁（两个请求共享前缀）时只有最后一次解锁才把共享段放回 evictable
- [ ] **锁的传播**：锁住叶子时所有祖先 `lock_ref ≥ 1`；`dec_lock_ref` 低于 0 断言失败
- [ ] **LRU 驱逐**：三个叶子按不同时间访问（patch `time.monotonic`），`evict(num_tokens=1)` 驱逐最久未访问的；`match_prefix` 会刷新访问时间、改变驱逐顺序
- [ ] **驱逐尊重锁**：被锁叶子及其祖先不被驱逐；全部被锁时 `evict` 返回 0 且不报错
- [ ] **级联驱逐**：叶子删掉后父节点成为无锁叶子，同一次 `evict` 可以继续驱逐它
- [ ] **释放正确性**：驱逐后 `FakeAllocator` 收到的 indices 恰好是被删节点的 value，无重复 free
- [ ] **page 对齐（page_size=4）**：insert 10 个 token 只存 8 个；match 7 个 token 的 key 只匹配到 4；分裂只发生在 page 边界；`child_key` 为首个 page 的 tuple
- [ ] **checkpoint（未完成请求 / chunked prefill）**：用 fake `ReqLike` 两次 checkpoint 同一请求（模拟两个 chunk），检查 `kv_indices` 被改写为树中 indices、重复 indices 被 free、锁从旧 last node 移到新 last node、`cache_protected_len` 更新
- [ ] **checkpoint 与共享前缀**：请求 B 与已缓存的请求 A 共享前缀但用了自己新分配的 indices，checkpoint 后 B 的重复部分被 free，B 改用 A 的 indices
- [ ] **reset / disable**：`reset()` 后回到空树；`disable=True` 时 match 恒为 0、insert 不入树、evict 为 no-op
- [ ] **随机 fuzz**：1000 轮随机 insert / match / lock / unlock / evict（page_size ∈ {1, 4}），对照一个"前缀集合"参考模型检查匹配长度，每步检查不变式和 allocator 无重复 free
- [ ] （可选）`extra_key` 隔离：相同 token、不同 `extra_key` 不共享节点

owner 写完后可对照 upstream 的 `test/registered/unit/mem_cache/test_radix_cache_unit.py`，看自己漏了哪些情况。

#### 7b 集成（🤖 agent 主写，owner 结对 debug，W2）

前置：S4（`Req`、`PrefillAdder`、`Scheduler`）、S5（`PagedTokenToKVPoolAllocator`、`ReqToTokenPool`、`ChunkCache`）。

- [ ] `PrefillAdder`：接入前 `match_prefix`，命中部分写入 `req.prefix_indices`，`inc_lock_ref(last_node)`；KV 不够时 `evict(EvictParams(num_tokens=缺口))` 再重试
- [ ] `zsgl/mem_cache/common.py::release_kv_cache(req, tree_cache, *, checkpoint)`：请求结束 / abort 时调用（abort 时 `checkpoint=False`）
- [ ] S6 的 chunked prefill 在每个 chunk 结束时调用 `tree_cache.checkpoint(req, up_to=...)`
- [ ] `--disable-radix-cache` 切到 `ChunkCache`；`--radix-eviction-policy`（upstream 字段 `radix_eviction_policy`，在 `srt/arg_groups/fields/memory.py`）
- [ ] 调度策略：先 FCFS；`lpm`（longest prefix match，upstream `SchedulePolicy` / `CacheAwarePolicy`）作为可选

**验收（7a + 7b 合起来即 S7 完成）**
- [ ] 7a 全部红色测试变绿，fuzz 1000 轮通过
- [ ] 共享 1k token system prompt 的 64 个请求：开 radix 与 `--disable-radix-cache` greedy 输出一致；prefill token 数下降 ≥ 90%；TTFT 明显下降
- [ ] 压测（混合 abort、chunked prefill、page_size ∈ {1, 16}）结束后 allocator 空闲数 + 树 `total_size` == 总容量（无泄漏）

#### 7c Owner stretch（W2 后半–W3，每项都直接对应 upstream 代码）

- [ ] **7c-1 page_size > 1 端到端**：与 `PagedTokenToKVPoolAllocator` 配合，处理残页（`cache_protected_len` 之外、不进树的尾部由 `release_kv_cache` 释放）；对照 upstream `RadixKey.page_aligned` / `child_key`、`radix_cache.py::checkpoint` 里关于 `protect_prefix` 的注释、`mem_cache/allocator/paged.py::free`
- [ ] **7c-2 驱逐策略变体**：抽出 `EvictionStrategy.get_priority(node)`，实现 LRU / LFU / FIFO / Priority（与 upstream `mem_cache/evict_policy.py` 的 `LRUStrategy`、`LFUStrategy`、`FIFOStrategy`、`PriorityStrategy` 同名）；用多轮对话 trace 比较命中率。upstream 还有 `TLRUStrategy`（尾延迟优化 LRU，arXiv:2510.15152）和 `SLRUStrategy`，读懂其一即可
- [ ] **7c-3 HiCache 读穿（host 层）**：驱逐时把 KV 备份到 CPU pinned memory 而不是直接丢弃；`match_prefix` 返回 `host_hit_length`，命中 host 时先 load back 再 prefill。upstream 现在**没有独立的 `HiRadixCache` 文件**，HiCache 已合并进 `mem_cache/unified_radix_cache.py`（`load_back`、`write_backup_storage`、`init_load_back`）、`managers/cache_controller.py::HiCacheController`、`mem_cache/host_memory.py`；概念见 `z2s/part3/第3章_分层缓存.md`
- [ ] **7c-4 `evict` 不再遍历整棵树**：7a 的版本每次 `evict` 都遍历全树收集没加锁的叶子，改成一直维护 `evictable_leaves` 集合。要同步更新的地方：`insert`（加入新节点，父节点移除）、`inc_lock_ref` 0→1（移除）、`dec_lock_ref` 1→0（是叶子则加入）、`evict`（移除，父节点可能加入）、`reset`（清空）。先用 benchmark 确认 `evict` 确实占时间再做；正确性由现有的 fuzz 测试保证，并在 `check_invariants` 里加一条：集合等于现算的结果

**参考**
- mini-sglang：`minisgl/kvcache/radix_cache.py`, `kvcache/base.py`, `scheduler/cache.py`, `scheduler/prefill.py::_try_allocate_one`
- SGLang：`srt/mem_cache/radix_cache.py`（`RadixKey`, `TreeNode`, `RadixCache`：`match_prefix`, `insert`, `checkpoint`, `evict`, `inc_lock_ref`, `dec_lock_ref`, `evictable_size`, `protected_size`, `_split_node`, `_match_prefix_helper`, `_insert_helper`）、`srt/mem_cache/base_prefix_cache.py`（`MatchPrefixParams`, `InsertParams`, `EvictParams`, `MatchResult`, `BasePrefixCache`）、`srt/mem_cache/common.py::release_kv_cache`、`srt/mem_cache/evict_policy.py`、`srt/managers/schedule_policy.py`（`CacheAwarePolicy`）；测试 `test/registered/unit/mem_cache/test_radix_cache_unit.py`、`test_decode_radix_lock_ref.py`
- z2s：`part2/第8章_RadixAttention与前缀缓存.md`, `part2/第8章_RadixAttention与前缀缓存_代码.md`

**依赖**：7a 只依赖 S0（以及 agent Day 1 写的 `base_prefix_cache.py`、fake allocator、红色测试）；7b 依赖 S4、S5（S6 的 checkpoint 调用点在 S6 合入后补）。

### Part A 完成判定

- [ ] S0–S5、S7 全部打勾
- [ ] `python -m zsgl --model-path ~/models/Qwen3-0.6B` 启动后，`openai` client 并发 32 请求、stream 正常、输出与 HF 一致
- [ ] 实验 X1（radix 消融）报告完成
- [ ] owner 能对照"命名与目录约定"表，讲清 SGLang 里一个请求从 `TokenizerManager` 到 `Scheduler.run_batch` 再回来、途中如何经过 `RadixCache.match_prefix` / `checkpoint` / `release_kv_cache` 的路径（为 contribution 做准备）

---

# Part B — 对齐 mini-sglang（S6、S8–S14）

全部 🤖 agent（S6 在日程上属于 W1 末 / W2 初，但功能上归 Part B）。owner 只 review 接口与实验结论，代码细节由 agent 交叉 review；每个 Stage 的 PR 描述里必须写清是否改动了 `base_prefix_cache.py`、allocator 或 `Req` 字段，以及对应的 X4 benchmark 结果。

### Stage 6 — Chunked Prefill 👤 owner · W1 D6–D7（可能滑到 W2 Mon–Tue）

- [x] 完成（2027-01-01；测试：`pytest tests/managers -m chunked`）

**依赖的接口**（S4）：`PrefillAdder`（token budget 逻辑）、`Req` 的 `prefix_indices` / `extend_input_len` / `fill_ids`、`Scheduler.get_new_batch_prefill()` 和 `process_batch_result()` 的边界。S5 合入后再补 page_size > 1 的测试；S7b 时在每个 chunk 结束处调用 `RadixCache.checkpoint(req, up_to=...)`（旧名 `cache_unfinished_req`），并补与 radix 交互的测试。

**目标**：长 prompt 切块 prefill，限制单步 token 数与峰值显存。

**要做**
- [x] `Scheduler.chunked_req`：未 prefill 完的请求不采样、不进 decode，下一轮继续
- [x] `PrefillAdder` 按 `--chunked-prefill-size`（SGLang 参数名）切块

**参考**
- mini-sglang：`minisgl/scheduler/prefill.py`（`ChunkedReq`, `PrefillAdder`）、`docs/features.md#chunked-prefill`
- SGLang：`srt/managers/scheduler.py`（`chunked_req`, `stash_chunked_request`, `get_next_batch_to_run` 中的 chunked 分支）、`srt/managers/schedule_policy.py::PrefillAdder`；测试参考 `test/registered/chunked_prefill/`
- z2s：`part2/第6章_ContinuousBatching与调度.md`（图 6-7）

**验收**
- [ ] CPU：8k token prompt + chunk 512 → 恰好 16 个 chunk，中间 chunk 不产生输出
- [ ] gpu：chunk ∈ {128, 512, 2048, 不切} 时 greedy 输出完全一致
- [ ] 峰值显存随 chunk size 下降

**依赖**：S4（S5、S7 补测试）。

---

### Stage 8 — 高性能 Attention 后端：FlashInfer / FlashAttention / Hybrid 🤖 agent · W3

- [ ] 完成

**依赖的接口**（S4/S5）：`AttentionBackend` 三个方法签名；`ForwardBatch` 的 `forward_mode`、`seq_lens`、`req_pool_indices`、`out_cache_loc`、`extend_prefix_lens`、`extend_seq_lens`；`ReqToTokenPool.req_to_token`；`MHATokenToKVPool.get_kv_buffer` / `set_kv_buffer`；page_size。

**目标**：用 paged attention kernel 替换 torch 参考后端；prefill / decode 可用不同后端。对应 z2s Part III 第 1 章。

**要做**
- [x] `zsgl/layers/attention/flashinfer_backend.py`：`BatchPrefillWithPagedKVCacheWrapper` / `BatchDecodeWithPagedKVCacheWrapper`，plan / run 分离
- [ ] `flashattention_backend.py`（FA3 仅 SM90；在本机只能写好代码 + 跳过测试）
- [ ] `trtllm_mha_backend.py`
- [x] `attention_registry.py` + hybrid（prefill / decode 分开选，`--attention-backend` / `--prefill-attention-backend` / `--decode-attention-backend`，SGLang 参数名）
- [x] 保留 `torch_native` 作 oracle

**参考**
- mini-sglang：`minisgl/attention/base.py`, `attention/fi.py`, `attention/fa.py`, `attention/trtllm.py`, `attention/__init__.py`, `engine/engine.py::_adjust_config`
- SGLang：`srt/layers/attention/base_attn_backend.py`、`flashinfer_backend.py`、`flashattention_backend.py`、`trtllm_mha_backend.py`、`triton_backend.py`、`torch_native_backend.py`、`attention_registry.py`；架构判断 `srt/utils/device.py::is_sm120_supported` / `is_blackwell_supported`
- z2s：`part3/第1章_注意力后端.md`

**硬件注意**：RTX 5090 = SM120，RTX 4060 = SM89。mini-sglang 的 `auto` 判断是 arch ≥ 10.0 → `trtllm`，所以在 5090 上会选 trtllm。而 SGLang upstream 的 `trtllm_mha_backend.py` 注释写明 **SM120 走 `trtllm_fmha_v2_prefill` + XQA decode，SM100 才走 TRTLLM-GEN**；`flashattention_backend.py` 也有 SM120 专用的 FA4 路径。所以：(1) 先在 5090 上实测 FlashInfer（`fi`）作为默认；(2) trtllm 在 SM120 上按 upstream 的分支选 kernel；(3) 实测结果写进 `benchmark/results/`——这本身就是一个潜在的 upstream 贡献点（见文末）。

**验收**
- [x] 随机 varlen batch + 随机 page table：`fi` 与 fp32 结果的误差不大于 torch 后端（bf16）的 1.5 倍或 1e-2（原标准是两个 bf16 结果相差 < 1e-2，低于 bf16 在 [2, 4) 的刻度 0.0156，达不到）
- [x] S4 / S6 / S7 在 `fi` 下的端到端测试（`tests/managers/test_scheduler_flashinfer.py`；`fi` 不支持 fp32，所以用 fp32 模型核对每个 token，而不是逐 token 相等）
- [x] bench.py 吞吐相比 Part A（torch 后端）显著提升：578.4 → 5849.8 tok/s

**依赖**：S5。

---

### Stage 9 — CUDA Graph 🤖 agent · W3

- [x] 完成（2027-01-01，报告 `benchmark/results/x4_cuda_graph.md`；nsys launch gap 未测）

**依赖的接口**：`ModelRunner.forward` 的 decode 路径能接受固定形状输入（`input_ids`、`positions`、`out_cache_loc` 由外部 buffer 提供）；S8 的后端需提供 `init_cuda_graph_state(max_bs, max_num_tokens)` 以及 capture / replay 时各一个 metadata 初始化方法（`init_cuda_graph_state` 与 SGLang `AttentionBackend` 同名；capture / replay 两个方法在 upstream 已多次重命名，以 `base_attn_backend.py` 当前版本为准）。

**要做**
- [x] `zsgl/model_executor/cuda_graph_runner.py::CudaGraphRunner`：按 bs 列表 capture、`can_run`、pad 到最近 bs、replay；`--cuda-graph-max-bs`、`--disable-decode-cuda-graph`（SGLang 已把 `--disable-cuda-graph` 标为旧名）
- [x] capture 前后显存日志

**参考**
- mini-sglang：`minisgl/engine/graph.py`, `attention/utils.py`, `attention/fi.py`
- SGLang：`srt/model_executor/runner/decode_cuda_graph_runner.py::DecodeCudaGraphRunner`、`runner/base_cuda_graph_runner.py`、`flashinfer_backend.py` 中的 cuda graph metadata 方法
- z2s：`part4/第2章_Profiling与Trace分析.md`（nsys 看 launch gap）

**验收**
- [x] 开 / 关 CUDA graph greedy 输出一致（含需要 padding 的 bs）；测试比较的是补齐到相同 bs 后的 logits，要求逐位相等
- [x] 单请求 decode TPOT 下降 ≥ 1.5×（Qwen3-0.6B，5090）：3.2×
- [x] bench.py 吞吐提升记入 bench log：5849.8 → 7409.0 tok/s

**依赖**：S8。

---

### Stage 10 — Overlap Scheduling 🤖 agent · W3（可能滑到 W4）

- [ ] 完成

**依赖的接口**：S4 `Scheduler` 的 `get_next_batch_to_run` / `run_batch` / `process_batch_result` 三段式边界；allocator 的 `free` 能延迟执行。

**目标**：GPU 跑第 N 步时，CPU 准备第 N+1 步、处理第 N−1 步结果。

**要做**
- [ ] `Scheduler.event_loop_overlap()`：结果延迟一轮处理；独立 stream + event；下一步输入引用上一步 GPU 上的输出 token（future token ids）
- [ ] allocator 延迟释放区间
- [ ] `zsgl/environ.py`：`ZSGL_DISABLE_OVERLAP_SCHEDULE` 等（SGLang CLI 对应 `--disable-overlap-schedule`）

**参考**
- mini-sglang：`minisgl/scheduler/scheduler.py`（`overlap_loop`, `_process_last_data`）、`scheduler/cache.py::lazy_free_region`、`env.py`
- SGLang：`srt/managers/scheduler.py::event_loop_overlap`、`srt/managers/overlap_utils.py::FutureMap`、`srt/environ.py`

**验收**
- [ ] 开 / 关 overlap greedy 输出一致（abort、chunked prefill、radix 命中混合）
- [ ] 1000 请求压测，每步 `check_integrity` 通过
- [ ] bench.py 吞吐 overlap 开 ≥ 关 × 1.1

**依赖**：S9（S8 后即可做，叠加 CUDA graph 才有真实收益）。

---

### Stage 11 — 多进程架构：TokenizerManager / DetokenizerManager / Scheduler 🤖 agent · W3

- [ ] 完成

**依赖的接口**：`Scheduler` 的 `recv_requests()` 入口与 `process_batch_result()` 产出（rid、新 token ids、finished、finish reason）；`Req` 构造参数。S3 的 server 改为对接 `TokenizerManager`。

**要做**
- [ ] `zsgl/managers/io_struct.py`：`GenerateReqInput`、`TokenizedGenerateReqInput`、`BatchTokenIDOutput`、`BatchStrOutput`、`AbortReq`（SGLang 同名）；msgpack / msgspec 序列化（**不用 pickle**，SGLang 代码规范明确禁止反序列化不可信 pickle）
- [ ] ZMQ 封装（ipc 地址带唯一后缀）
- [ ] `zsgl/managers/tokenizer_manager.py`（在 HTTP 进程内，chat template、按 rid 分发结果）、`detokenizer_manager.py`（增量 detokenize，正确处理跨 token 的 UTF-8）
- [ ] `zsgl/entrypoints/http_server.py::launch_server`：启动 / 关闭子进程
- [ ] Interactive shell（`--shell`、`/reset`）
- [ ] online bench：`benchmark/online/bench_simple.py` + `zsgl/bench/client.py`（TTFT / TPOT / 吞吐）

**参考**
- mini-sglang：`minisgl/message/*.py`, `utils/mp.py`, `tokenizer/*.py`, `scheduler/io.py`, `server/launch.py`, `server/api_server.py`, `shell.py`, `tests/misc/test_serialize.py`, `benchmark/client.py`, `benchmark/online/bench_simple.py`
- SGLang：`srt/managers/tokenizer_manager.py`、`srt/managers/detokenizer_manager.py`、`srt/managers/io_struct.py`、`srt/entrypoints/http_server.py::launch_server`、`srt/entrypoints/engine.py`
- z2s：`part2/第2章_一个请求的旅程*.md`, `part2/第9章_多进程与张量并行.md`；`part1/第5章_Benchmark入门.md`

**验收**
- [ ] 所有消息类型 round-trip（CPU）
- [ ] 中文 / emoji 增量解码与一次性解码一致
- [ ] S3 的 API 测试在多进程模式下通过；Ctrl-C 后无残留进程
- [ ] bench_simple（batch 64、输入 ≤ 8192）记录 TTFT / TPOT

**依赖**：S3、S4。

---

### Stage 12 — Tensor Parallelism 🤖 agent · W3（可能滑到 W4）

- [ ] 完成

**依赖的接口**：S1 的 `linear.py` 三个 parallel linear 类和 `vocab_parallel_embedding.py`（在其中补 TP 切分逻辑）；S4 的 `Scheduler` 在多 rank 下行为一致（decode batch 内请求顺序必须在所有 rank 上相同，参考 mini-sglang commit `9a91cfa`）。

**要做**
- [ ] `zsgl/distributed/parallel_state.py`（tp group 初始化）、`communication_op.py`（`tensor_model_parallel_all_reduce` / `all_gather`，SGLang 同名）
- [ ] parallel linear / vocab parallel embedding 的 TP 切分；kv_heads 不够分时复制
- [ ] 权重加载按 rank 分片
- [ ] rank 0 收消息后广播（CPU group），rank 0 回复 detokenizer
- [ ] `--tp-size N`

**参考**
- mini-sglang：`minisgl/distributed/*.py`, `layers/linear.py`, `layers/embedding.py`, `models/weight.py::_shard_tensor`, `scheduler/io.py`, `engine/engine.py::_init_communication`, `tests/kernel/test_comm.py`
- SGLang：`srt/distributed/parallel_state.py`、`srt/distributed/communication_op.py`、`srt/layers/linear.py`、`srt/layers/vocab_parallel_embedding.py`、`srt/managers/scheduler.py`（`recv_requests` 中的 broadcast）
- z2s：`part2/第9章_多进程与张量并行*.md`；`part3/第4章_横向扩展.md`

**硬件注意**：异构双卡（5090 32GB + 4060 Laptop 8GB），P2P 很可能不可用。TP=2 只验证**正确性**；显存按小卡算。

**验收**
- [ ] all-reduce / all-gather 与单卡一致（2 gpu）
- [ ] Qwen3-0.6B `--tp-size 2` 与 `--tp-size 1` greedy 输出一致（若 reduce 顺序导致差异：前 32 token 一致 + logits diff < 5e-2）
- [ ] TP=2 下 abort、radix 命中、chunked prefill 混合压测无死锁

**依赖**：S11。

---

### Stage 13 — 自定义 Kernel：KV store / indexing / radix compare / PyNCCL 🤖 agent · 三周之后（可选）

- [ ] 完成

**依赖的接口**：`MHATokenToKVPool.set_kv_buffer`（替换内部实现，不改签名）；`RadixCache` 的 key 比较函数（抽成可替换的函数）。

**要做**：tvm-ffi JIT 加载框架；`store.cu`（按 `out_cache_loc` 写 KV）；`index.cu`；`radix.cpp::fast_compare_key`；PyNCCL（`--disable-pynccl` 回退）；kernel 带宽 benchmark。

**参考**
- mini-sglang：`minisgl/kernel/*.py`, `kernel/csrc/**`, `distributed/impl.py`, `benchmark/perf.py`, `tests/kernel/*.py`
- SGLang：`docs/docs/developer_guide/development_jit_kernel_guide.mdx`；`srt/distributed/` 下的 pynccl 相关实现

**验收**：移植 `tests/kernel/*` 与 torch 逐元素一致；kernel 带宽 ≥ torch 版；端到端吞吐不低于 S10。

**依赖**：S8、S7、S12。

---

### Stage 14 — 更多模型：Llama / Qwen2 / Mistral / Qwen3-MoE 🤖 agent · 三周之后（可选）

- [ ] 完成

**依赖的接口**：S1 的 layers 与 `Qwen3ForCausalLM` 结构（新模型复用同一套 layer）；权重加载的合并规则。

**要做**：`zsgl/models/registry.py`（按 HF `architectures` 选类）；`llama.py`、`qwen2.py`（qkv bias）、`mistral.py`；`qwen3_moe.py` + Triton fused MoE + expert 权重 stack / TP 分片。

**参考**
- mini-sglang：`minisgl/models/register.py`, `models/llama.py`, `models/qwen2.py`, `models/mistral.py`, `models/qwen3_moe.py`, `layers/moe.py`, `moe/*.py`, `kernel/triton/fused_moe.py`
- SGLang：`srt/models/registry.py`、`srt/models/llama.py`、`srt/models/qwen2.py`、`srt/models/qwen3_moe.py`、`srt/layers/moe/fused_moe_triton/`；`docs/docs/developer_guide/evaluating_new_models.mdx`

**验收**：每个架构一个小模型 greedy 64 token 与 HF 一致；fused MoE kernel 与逐 expert torch 实现一致；Qwen3-MoE 端到端（放不下则 dummy weight + 截断层数）。

**依赖**：S1、S8、S12。

---

### 完成判定（对齐 mini-sglang）

- [ ] 差距表所有行变为 done
- [ ] CLI 覆盖 `minisgl/server/args.py` 的功能（参数名用 SGLang 的）
- [ ] 同机同配置下，`benchmark/offline/bench.py` 吞吐 ≥ mini-sglang 的 90%，`bench_simple.py` 的 TTFT / TPOT ≤ mini-sglang 的 1.1×

## 扩展阶段（超出 mini-sglang，可选，三周之后）

- [ ] **E1 Speculative Decoding**：`z2s/part2/第10章_投机解码*.md`；SGLang `srt/speculative/`
- [ ] **E2 量化**（FP8 KV cache、W8A8 / W4A16）：`z2s/part3/第2章_量化与低精度推理.md`；SGLang `srt/layers/quantization/`
- [ ] **E3 HiCache**：`z2s/part3/第3章_分层缓存.md`
- [ ] **E4 DP Attention / EP / PP、PD 分离**：`z2s/part3/第4章_横向扩展.md`, `第5章_PrefillDecode分离.md`；SGLang `srt/disaggregation/`

---

## 测试与 Benchmark 环境

**硬件**
- GPU：RTX 5090（32 GB，SM120 / Blackwell 消费级）——主开发卡，所有单卡 benchmark 在这张卡上跑
- GPU：RTX 4060 Laptop（8 GB，SM89 / Ada）——TP=2 正确性测试、非 Blackwell 架构回退验证
- 单卡测试固定 `CUDA_VISIBLE_DEVICES`（先用 `nvidia-smi -L` 确认 5090 的编号）

**模型**
- 主测试模型：`~/models/Qwen3-0.6B`（本地已有，bf16 safetensors）
- 其余模型按需下载到 `~/models/<name>`；测试通过 `ZSGL_TEST_MODEL` 或 fixture 指定，测试里不联网下载

**Python 环境**
- 系统 base python 没有 torch；在仓库根目录 `uv venv --python 3.12`
- 依赖：`torch`（CUDA 12.8+、带 SM120）、`transformers`、`safetensors`、`fastapi`、`uvicorn`、`pyzmq`、`msgspec`/`msgpack`、`openai`、`flashinfer-python`（S2 sampler / S8 起）、`apache-tvm-ffi`（S13）
- A/B 对比：另建 venv 安装 mini-sglang（`uv pip install -e /home/essie/Desktop/mini-sglang`），不改其源码；SGLang 同理单独一个 venv（见下节）

**测试分层**
- `pytest -q tests -m "not gpu"`：纯 CPU（scheduler、allocator、radix tree、序列化、detokenize），每次提交必跑
- `pytest -q tests -m gpu`：GPU + 本地模型的端到端一致性
- `pytest -q tests -m multigpu`：2 卡测试

**Benchmark**
- 离线：`benchmark/offline/bench.py`，参数与 mini-sglang 一致（256 seq、输入 / 输出 100–1024 随机、`ignore_eos=True`、page_size 256、cuda graph max bs 256）
- 在线：`benchmark/online/bench_simple.py`（batch 64、输入 ≤ 8192）；之后可用 SGLang 的 `python -m sglang.benchmark.serving`（`docs/docs/developer_guide/bench_serving.mdx`）对 zsgl 的 OpenAI 接口压测，顺便熟悉 SGLang 的 benchmark 工具
- 结果按"实验计划"的约定写入 `benchmark/results/`；与 mini-sglang / SGLang 的对比见实验 X3

---

## 实验计划（🤖 agent 全权负责）

所有实验由 agent 设计、编写脚本、运行并写报告；owner 只读结论、提问题。约定：

- 脚本放 `benchmark/experiments/xN_*.py`（或 `.sh`），**可一键重跑**，参数写在脚本顶部或 `benchmark/experiments/configs/xN.yaml`
- 原始数据放 `benchmark/results/raw/xN/*.jsonl`（不必入库时加进 `.gitignore`，但报告里必须写清生成命令）
- 报告放 `benchmark/results/xN_<name>.md`：日期、commit、GPU（`nvidia-smi` 型号 + 驱动）、模型、完整命令、结果表、图（可选，存 `benchmark/results/img/`）、结论与异常
- 汇总表 `benchmark/results/README.md`：每个实验一行，链接到报告
- 统一硬件：RTX 5090 单卡（`CUDA_VISIBLE_DEVICES` 固定）；统一模型：`~/models/Qwen3-0.6B`；每组至少 3 次取中位数，先 warmup
- 指标定义与 z2s `part1/第5章_Benchmark入门.md` 一致：TTFT、TPOT / ITL、output throughput（tok/s）、request throughput（req/s），报 p50 / p99

| # | 实验 | 何时 | 依赖 | 脚本 | 指标 | 结果 |
|---|---|---|---|---|---|---|
| X1 | Radix cache 开 / 关消融 | W2（S7b 后） | S7b | `benchmark/experiments/x1_radix_ablation.py` | cache 命中率（命中 token / prompt token）、prefill token 总数、TTFT p50/p99、吞吐 | `benchmark/results/x1_radix_ablation.md` |
| X2 | 驱逐策略 × page_size | W3（S7b 后；策略变体待 S7c-2） | S7b、S5 | `benchmark/experiments/x2_eviction_pagesize.py` | 命中率、驱逐次数、TTFT、吞吐 | `benchmark/results/x2_eviction_pagesize.md` |
| X3 | 端到端对比：zero-sglang vs mini-sglang vs SGLang | W3（S8–S11 后），之后每个 Part B Stage 合入后重跑 | S11（OpenAI 接口） | `benchmark/experiments/x3_e2e_compare.sh` | 吞吐、TTFT、TPOT / ITL p50/p99 | `benchmark/results/x3_e2e_compare.md` |
| X4 | Part B 逐特性 benchmark | 每个 Stage 合入时 | S6、S8、S9、S10 | `benchmark/experiments/x4_<feature>.py` | 见下 | `benchmark/results/x4_<feature>.md` |

**X1 Radix cache 消融**
- 负载（前三种有共享前缀，最后一种作对照）：
  - 多轮对话：N 个会话 × M 轮，每轮带完整历史（可用 SGLang `--dataset-name agentic-trace` 的思路自己构造，或 ShareGPT 多轮）
  - few-shot：同一组 k-shot 示例 + 不同问题
  - 长 system prompt：SGLang bench 的 `generated-shared-prefix`（`--gsp-num-groups`、`--gsp-prompts-per-group`、`--gsp-system-prompt-len`、`--gsp-question-len`、`--gsp-output-len`）
  - 无共享前缀：`random` 数据集
- 对比：`--disable-radix-cache` vs 默认；再扫并发数（1 / 8 / 32 / 128）
- 预期：共享前缀负载 TTFT、吞吐显著改善；无前缀负载开销 ≤ 2%（若更大，说明 match / insert 开销值得优化——这本身是一个 upstream 话题）

**X2 驱逐策略与 page_size**
- 在 KV 容量被刻意压小（`--max-total-tokens` 调低）的条件下，用 X1 的多轮对话负载
- 扫 `page_size ∈ {1, 16, 64}` × 策略 `lru / lfu / fifo / priority`（策略变体由 owner 在 S7c-2 实现；未实现前只跑 LRU × page_size）
- 额外记录：page_size>1 时因残页不进树而损失的命中 token

**X3 端到端对比**
- 三个服务分别启动在不同端口，均用 OpenAI 兼容接口：
  - zero-sglang：`python -m zsgl --model-path ~/models/Qwen3-0.6B`
  - mini-sglang：独立 venv，`python -m minisgl --model ~/models/Qwen3-0.6B`
  - SGLang：独立 venv，`python -m sglang.launch_server --model-path ~/models/Qwen3-0.6B`
- 统一用 SGLang 的 serving bench 压测（`python -m sglang.benchmark.serving --backend sglang-oai-chat --base-url ... --dataset-name random|generated-shared-prefix --num-prompts ...`），三者参数完全相同
- 再用 mini-sglang 的 `benchmark/offline/bench.py` 设定做离线吞吐对比（zero-sglang 与 mini-sglang）
- 记录各自的 attention backend（5090 上 auto 选了什么）、CUDA graph / overlap 是否开启；三者配置不一致的地方必须写进报告

**X4 Part B 逐特性 benchmark**（每个 Stage 合入时 agent 跑一次，写入 `benchmark/results/x4_<feature>.md`）

| 特性 | 脚本 | 对照 | 指标 |
|---|---|---|---|
| Chunked prefill（S6） | `x4_chunked_prefill.py` | chunk ∈ {128, 512, 2048, 不切} | 峰值显存、长 prompt 存在时 decode 请求的 ITL p99、吞吐 |
| Attention 后端（S8） | `x4_attention_backend.py` | torch_native / fi / 其他可用后端 | kernel 时间（单测 microbench）、端到端吞吐 |
| CUDA graph（S9） | `x4_cuda_graph.py` | 开 / 关，bs ∈ {1, 8, 32, 128} | decode TPOT、nsys 中 launch gap |
| Overlap scheduling（S10） | `x4_overlap.py` | 开 / 关 | 吞吐、GPU 空闲时间占比 |
| 多进程（S11） | `x4_multiprocess.py` | 单进程 vs 多进程 | TTFT、tokenizer 成为瓶颈时的吞吐 |
| TP（S12） | `x4_tp.py` | tp 1 / 2（仅正确性 + 记录数值，异构卡不做性能结论） | 输出一致性、吞吐 |

---

## Path to SGLang contribution

目标：W3 后半开始，从"读懂对应模块"过渡到"提第一个被合入的 PR"。以下内容摘自本地 SGLang checkout 的 `docs/docs/developer_guide/contribution_guide.mdx`、`docs/docs/get-started/install.mdx`、`.github/pull_request_template.md`、`.github/MAINTAINER.md`。

### 1. 搭 dev 环境

```bash
# 先在 GitHub 上 fork sgl-project/sglang（新贡献者没有直接 push 权限）
cd /home/essie/Desktop/sglang          # 已有 upstream checkout；加上自己的 fork 作为 remote
git remote add fork git@github.com:<your_user>/sglang.git

uv venv --python 3.12 .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e "python"                # 官方 "From source" 安装方式（editable）

pip install pre-commit && pre-commit install
pre-commit run --all-files             # 提 PR 前必须通过；第一次失败就再跑一遍
```

- 官方推荐的完整开发环境是 Docker 容器：`docs/docs/developer_guide/development_guide_using_docker.mdx`。本机 5090 若遇到 kernel wheel 与 SM120 不匹配，优先用官方 nightly / docker 镜像，而不是自己编 `sgl-kernel`。
- 先跑通 Part 0 的"部署第一个 SGLang 服务"：`python -m sglang.launch_server --model-path ~/models/Qwen3-0.6B`（`z2s/part0/Part0-部署你的第一个SGLang服务.md`）。

### 2. 跑测试

```bash
# 单元测试（不需要起服务）
pytest test/registered/unit/mem_cache/ -v
python3 test/run_suite.py --hw cpu --suite base-a-test-cpu   # 与 CI 的 CPU suite 一致

# 单个注册测试文件：直接 python 运行，最接近 CI 的执行方式
python3 test/registered/unit/<area>/<test_file>.py
```

- 新加的 CI 测试必须继承 `CustomTestCase`（不是裸 `unittest.TestCase`），用 `register_*_ci(...)` 注册，并带 `__main__` 入口；CI 通过 `test/run_suite.py` 发现。
- 与 zero-sglang 对应的测试目录：`test/registered/unit/mem_cache/`（allocator / radix）、`test/registered/unit/managers/`（scheduler 组件）、`test/registered/unit/layers/attention/`、`test/registered/chunked_prefill/`。
- 影响模型输出的改动需要附 accuracy 结果，影响速度的改动需要附 benchmark / profiling（见贡献指南 "Test the accuracy" / "Benchmark the speed" 两节）。

### 3. PR 流程与规则

- **PR 标题格式**（CI 会检查）：`[Type] scope: title` 或 `[Type] [Hardware] scope: title`。Type ∈ `Feat / Fix / Refactor / Perf / Doc / Test / CI / Chore / Misc`；scope 必填（如 `scheduler`、`mem_cache/radix`、`attention`）；硬件标签单个大写，如 `[NVIDIA]`。例：`[Fix] attention: Fix KV cache indexing`。
- **PR 模板**（`.github/pull_request_template.md`）：Motivation / Modifications / Accuracy Tests / Speed Tests and Profiling / Checklist（pre-commit、单测、文档、benchmark、代码风格）。
- **合入流程**：ping Merge Oncall → 拿到 CODEOWNERS 和其他 reviewer 的 approve → CI 需要 `run-ci` label 且非 draft（有权限的人评论 `/tag-and-rerun-ci` 等触发；新贡献者请 reviewer 帮忙打 label）→ CI 全绿后由有 write 权限的人合入。详见 `.github/MAINTAINER.md`。
- **代码风格要点**（贡献指南 "Code style guidance"，与 zero-sglang 的习惯要对齐）：减少 CPU-GPU 同步（避免 `.item()` / `.cpu()`）；forward 里的运行时判断在 `__init__` 里缓存成 bool；函数尽量纯、不原地改参数；新数据容器用 `msgspec.Struct`；避免新增 mixin；函数 ~100 行以内、文件 2000 行以内；新硬件支持优先放新文件，通用路径（NVIDIA）放在 if/else 的第一个分支；不要 `pickle.loads` 不可信数据。
- 社区：Slack `slack.sglang.io`。

### 4. 找 good first issue

- GitHub label：[`good first issue`](https://github.com/sgl-project/sglang/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) 和 [`help wanted`](https://github.com/sgl-project/sglang/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)（贡献指南 "Tips for newcomers" 推荐的入口）。
- 再按 zero-sglang 做过的模块过滤：在 issue 搜索里加 `scheduler`、`radix`、`chunked prefill`、`memory pool`、`cuda graph`、`flashinfer`、`RTX 5090` / `sm120` / `Blackwell` 等关键词。
- 第一个 PR 建议从**测试或小 bug fix** 开始（`[Test]` / `[Fix]`），先熟悉 CI 和 review 流程，再碰性能改动。

### 5. 与 zero-sglang 对应的贡献方向

| # | 方向 | zero-sglang 里练过的 | SGLang 入口 | 可能的切入点 |
|---|---|---|---|---|
| 1 | **SM120 / RTX 5090（Blackwell 消费级）支持** | S8 在 5090 上实测各后端 | `srt/layers/attention/trtllm_mha_backend.py`（SM120 走 fmha_v2 + XQA）、`flashattention_backend.py`（SM120 FA4 路径）、`flashinfer_backend.py`、`srt/utils/device.py::is_sm120_supported`、`srt/layers/moe/moe_runner/deep_gemm_sm120.py` | 在 5090 上跑 Qwen3 系列 + 各 attention backend 的 accuracy / 速度矩阵，发现的崩溃或回退缺失提 `[Fix] [NVIDIA] attention: ...`；补 SM120 的测试覆盖或文档（`docs/docs/hardware-platforms/`）。这是本机硬件的独特优势——CI 上很少有消费级 Blackwell 卡 |
| 2 | **Radix cache / prefix cache**（首选） | S7（owner 手写）、X1/X2 实验 | `srt/mem_cache/radix_cache.py`、`base_prefix_cache.py`、`evict_policy.py`；测试 `test/registered/unit/mem_cache/` | 补边界测试（page_size > 1 的 key 对齐、lock_ref 平衡、evict 只动叶子）；小的正确性 fix；`evict_policy.py` 的策略改进（结合 X2 数据）；`unified_radix_cache.py` 中 HiCache 路径的测试 / 文档（结合 S7c-3） |
| 3 | **Memory pool / allocator** | S2、S5 | `srt/mem_cache/memory_pool.py`（`ReqToTokenPool`, `MHATokenToKVPool`）、`srt/mem_cache/allocator/{token,paged}.py` | 分配 / 释放路径的单测、`check_integrity` 类诊断工具、显存估算在小显存卡（4060 8GB）上的问题 |
| 4 | **Scheduler / chunked prefill / overlap** | S4、S6、S10 | `srt/managers/scheduler.py`（`get_next_batch_to_run`, `get_new_batch_prefill`, `event_loop_overlap`）、`schedule_policy.py::PrefillAdder`、`overlap_utils.py` | 先读懂再提 `[Test] scheduler: ...`；chunked prefill / abort 交互的边界 bug。注意 `scheduler.py` 很大，改动前先在 issue / Slack 确认方向 |
| 5 | **CUDA graph / benchmark & profiling** | S9、bench log | `srt/model_executor/runner/decode_cuda_graph_runner.py`、`python -m sglang.benchmark.serving`、`docs/docs/developer_guide/benchmark_and_profiling.mdx` | 用 `z2s/part4/第2章_Profiling与Trace分析.md` 的方法在 5090 上做 profiling，复现并定位一个性能 issue |

**建议节奏**：W3 → SGLang dev env、跑通 `test/registered/unit/mem_cache/`、逐函数对照 upstream `radix_cache.py` 与自己的 S7a，选定第一个 mem_cache / radix 方向的 issue；第 4 周 → 第一个 `[Test]` 或 `[Fix]` PR（`scope` 用 `mem_cache` 或 `radix`）；之后 → 方向 1（5090 / SM120）或 4/5 的较大改动。
