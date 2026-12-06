# zero-sglang Roadmap

## 目标

zero-sglang 的最终目标是**从零手写一个功能对齐 [mini-sglang](https://github.com/sgl-project/mini-sglang) 的推理引擎**：OpenAI-compatible API server、tokenizer/detokenizer 进程、Scheduler + Continuous Batching、Paged KV Cache + Radix Prefix Cache、Chunked Prefill、Overlap Scheduling、CUDA Graph、FlashInfer/FlashAttention 后端、Tensor Parallelism，以及 Llama / Qwen2 / Qwen3 / Qwen3-MoE / Mistral 模型支持。

实现路线参照 [zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang) Part II 的"问题驱动、增量实现"思路：每个阶段先看清当前版本的瓶颈，只引入一个主要机制，再用正确性测试或 benchmark 证明它有效。每个阶段都应能单独完成、单独测试、单独提交。

> 参考仓库（只读）：
> - mini-sglang：`/home/essie/Desktop/mini-sglang`（下文路径均相对 `python/minisgl/`，除非以 `tests/`、`benchmark/`、`docs/` 开头）
> - zero-to-sglang：`/home/essie/Desktop/zero-to-sglang/course-material/ch/`（下文简写为 `z2s/`）
> - SGLang upstream：`/home/essie/Desktop/sglang`（只在"对照真实 SGLang"时查阅）
> - zero_vllm：`/home/essie/Desktop/zero_vllm`（同一作者的姊妹项目，其 `ROADMAP.md` 的"每个 milestone 一个 commit + 固定验收命令"做法在这里沿用）

## 当前状态（2026-12-06）

zero-sglang 目前**还没有任何推理引擎代码**，仓库里只有学习资料：

| 路径 | 内容 |
|---|---|
| `sglang-omni-learning/docs/` | sglang-omni 的架构、请求 trace、scheduler deep dive、通信、Qwen3-Omni pipeline 等阅读笔记 |
| `sglang-omni-learning/explorer/` | 基于 Vite + React 的交互式代码浏览器（独立运行，不依赖 sglang-omni checkout） |

没有 Python 包、没有 `pyproject.toml`、没有测试。因此 Stage 0 从搭建包结构和测试基线开始；已有的 `sglang-omni-learning/` 保持不动，与引擎代码并存。

## 功能差距表（mini-sglang → zero-sglang）

以下清单来自 mini-sglang 源码本身（约 8.6k 行 Python + 少量 CUDA/C++），而不是 README 宣传。

| mini-sglang 功能 | mini-sglang 文件 | zero-sglang 状态 | 对应 Stage |
|---|---|---|---|
| 核心数据结构 `SamplingParams` / `Req` / `Batch` / `Context` | `core.py` | missing | 2, 4 |
| 模型层：Linear（含 TP 切分）、RMSNorm、Embedding / LM head、RoPE、SiLU-gate | `layers/linear.py`, `layers/norm.py`, `layers/embedding.py`, `layers/rotary.py`, `layers/activation.py`, `layers/base.py` | missing | 1 |
| Attention layer（调用后端） | `layers/attention.py` | missing | 1, 4 |
| 模型：Qwen3 | `models/qwen3.py`, `models/utils.py`, `models/config.py`, `models/base.py`, `models/register.py` | missing | 1 |
| 模型：Llama / Qwen2 / Mistral | `models/llama.py`, `models/qwen2.py`, `models/mistral.py` | missing | 14 |
| 模型：Qwen3-MoE + Fused MoE（Triton） | `models/qwen3_moe.py`, `layers/moe.py`, `moe/fused.py`, `moe/base.py`, `kernel/triton/fused_moe.py`, `kernel/moe_impl.py` | missing | 14 |
| HF safetensors 权重加载（合并 qkv / gate_up、TP 分片、expert stack） | `models/weight.py`, `utils/hf.py` | missing | 1, 12, 14 |
| Dummy weight（测试用） | `server/args.py --dummy-weight`, `engine/engine.py` | missing | 1 |
| Sampler：greedy / temperature / top-k / top-p（FlashInfer sampling） | `engine/sample.py` | missing | 2 |
| Engine：模型 + KV pool + attention backend + 显存估算 | `engine/engine.py`, `engine/config.py` | missing | 4, 5 |
| KV Cache pool（MHA，按层 K/V） | `kvcache/mha_pool.py`, `kvcache/base.py` | missing | 2, 4 |
| Page table / req slot 管理 | `scheduler/table.py`, `scheduler/cache.py` | missing | 4, 5 |
| Paged KV Cache（`--page-size`, `--num-pages`, `--memory-ratio`） | `scheduler/cache.py`, `engine/engine.py::_determine_num_pages` | missing | 5 |
| Naive cache manager（`--cache naive`） | `kvcache/naive_cache.py` | missing | 5 |
| Radix prefix cache（match / insert / lock / LRU evict） | `kvcache/radix_cache.py`, `kernel/radix.py`, `kernel/csrc/src/radix.cpp` | missing | 7, 13 |
| Scheduler 主循环 + Continuous Batching（prefill 优先，否则 decode） | `scheduler/scheduler.py`, `scheduler/prefill.py`, `scheduler/decode.py` | missing | 4 |
| Chunked Prefill（`--max-prefill-length`） | `scheduler/prefill.py`（`ChunkedReq`, `PrefillAdder`） | missing | 6 |
| Overlap Scheduling（`MINISGL_DISABLE_OVERLAP_SCHEDULING`） | `scheduler/scheduler.py::overlap_loop`, `engine/engine.py` | missing | 10 |
| CUDA Graph capture / replay（`--cuda-graph-max-bs`） | `engine/graph.py`, `attention/utils.py` | missing | 9 |
| Attention 后端接口 + Hybrid（prefill/decode 分别选后端） | `attention/base.py`, `attention/__init__.py` | missing | 4, 8 |
| FlashInfer 后端（`fi`） | `attention/fi.py` | missing | 8 |
| FlashAttention 3 后端（`fa`，sgl_kernel） | `attention/fa.py` | missing | 8 |
| TensorRT-LLM fmha 后端（`trtllm`） | `attention/trtllm.py` | missing | 8 |
| KV store / indexing 自定义 CUDA kernel（tvm-ffi JIT） | `kernel/store.py`, `kernel/csrc/jit/store.cu`, `kernel/index.py`, `kernel/csrc/jit/index.cu`, `kernel/utils.py` | missing | 13 |
| Tensor Parallelism（all-reduce / all-gather，torch.distributed 或 PyNCCL） | `distributed/impl.py`, `distributed/info.py`, `kernel/pynccl.py`, `kernel/csrc/src/pynccl.cu` | missing | 12, 13 |
| 多 rank 消息广播、rank 0 收发 | `scheduler/io.py` | missing | 11, 12 |
| 进程间消息与序列化（ZMQ + msgpack） | `message/*.py`, `utils/mp.py` | missing | 11 |
| Tokenizer / Detokenizer worker（可多 tokenizer，增量 detokenize） | `tokenizer/server.py`, `tokenizer/tokenize.py`, `tokenizer/detokenize.py` | missing | 11 |
| 进程启动编排 | `server/launch.py`, `__main__.py` | missing | 11 |
| API server：`/generate`, `/v1/chat/completions`（stream / non-stream）, `/v1/models`，断连 abort | `server/api_server.py` | missing | 3, 11 |
| CLI 参数 | `server/args.py`, `engine/config.py`, `scheduler/config.py` | missing | 3, 11 |
| Interactive shell（`--shell`, `/reset`） | `server/api_server.py::shell`, `shell.py` | missing | 11 |
| 离线 Python API `LLM.generate` | `llm/llm.py` | missing | 4 |
| 环境变量配置 | `env.py` | missing | 10 |
| Benchmark：离线吞吐、在线 batch / trace replay、kernel perf | `benchmark/offline/bench.py`, `benchmark/offline/bench_wildchat.py`, `benchmark/online/bench_simple.py`, `benchmark/online/bench_qwen.py`, `benchmark/client.py`, `benchmark/perf.py` | missing | 4, 11, 13 |
| 测试：cache 分配/驱逐、scheduler、kernel、通信、序列化 | `tests/core/*`, `tests/kernel/*`, `tests/misc/test_serialize.py` | missing | 各 Stage |
| 学习资料 / 代码浏览器 | — | done（sglang-omni 方向，非 mini-sglang 功能） | — |

**不在 mini-sglang 中、但 zero-to-sglang 讲到的内容**：Speculative Decoding（`z2s/part2/第10章`）、量化、HiCache、DP Attention / EP / PP、PD 分离（`z2s/part3`）。这些放在文末"扩展阶段"，不计入对齐 mini-sglang 的主线。

## 设计约定

- 包名 `zsgl`，源码放 `python/zsgl/`，测试放 `tests/`，benchmark 放 `benchmark/`；目录划分尽量与 `minisgl` 同构（`core.py`, `layers/`, `models/`, `kvcache/`, `attention/`, `scheduler/`, `engine/`, `message/`, `tokenizer/`, `server/`, `distributed/`, `kernel/`），方便逐文件对照。
- **先写 torch 参考实现，再换高性能 kernel**：每个新机制先用纯 PyTorch 写出正确版本并留作测试 oracle，再接 FlashInfer / CUDA kernel。
- 每个 Stage 一个（或少量）commit；提交前跑本 Stage 的验收命令和 `pytest -q tests -m "not gpu"`（CPU 测试）以及 `pytest -q tests -m gpu`（GPU 测试）。
- 正确性基线：HF `transformers` 的 `AutoModelForCausalLM` 在同一 dtype 下的 greedy 输出。

---

## Stages

依赖关系总览：

```text
S0 骨架
 └─ S1 Qwen3 前向 ── S2 KV Cache + Sampler ── S3 HTTP / Streaming
                         └─ S4 Continuous Batching ── S5 Paged KV ── S6 Chunked Prefill
                                                          └─ S7 Radix Cache
                                                     S5 ── S8 FlashInfer/FA 后端 ── S9 CUDA Graph ── S10 Overlap
                         S3 + S4 ── S11 多进程架构 ── S12 Tensor Parallelism
                         S8 + S12 ── S13 自定义 kernel（可选性能项）
                         S1 + S12 ── S14 更多模型 + MoE
```

### Stage 0 — 项目骨架与测试基线

- [ ] 完成

**目标**：让代码可安装、可 import，给后续每个阶段一条固定的测试命令。

**要做**
- [ ] `pyproject.toml`（`package-dir = {"" = "python"}`，依赖分组：`dev`、`gpu`；版本约束参照 mini-sglang 的 `torch<2.10`、`transformers>=4.56,<=4.57.3`）
- [ ] `python/zsgl/__init__.py`、`python/zsgl/utils/logger.py`、`python/zsgl/utils/registry.py`
- [ ] `tests/conftest.py`：注册 `gpu` marker，无 CUDA 时自动 skip；提供 `qwen3_path` fixture（默认 `~/models/Qwen3-0.6B`，可用 `ZSGL_TEST_MODEL` 覆盖）
- [ ] `.gitignore` 加 Python / venv / cache 条目（保留 explorer 的 node 相关条目）

**参考**：mini-sglang `pyproject.toml`、`utils/logger.py`、`utils/registry.py`；zero_vllm `ROADMAP.md` M0。

**验收**
```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
python -c "import zsgl"
pytest -q tests
```

**依赖**：无。

---

### Stage 1 — 第一个 200 行：Qwen3 前向与朴素生成

- [ ] 完成

**目标**：手写 Qwen3 的完整前向，并用"每步重算全部历史"的朴素循环生成文本，输出与 HF 一致。对应 z2s 第 3 章。

**要做**
- [ ] `python/zsgl/models/config.py`：从 HF `config.json` 解析 `ModelConfig`（hidden、heads、kv_heads、head_dim、rope_theta、tie_word_embeddings 等）
- [ ] `python/zsgl/layers/`：`embedding.py`（VocabEmbedding + LM head，支持 tied weight）、`norm.py`（RMSNorm、fused add+norm 可后补）、`rotary.py`（RoPE）、`activation.py`（SiLU gate）、`linear.py`（先不做 TP 切分，但保留 qkv / gate_up 合并投影的接口）、`attention.py`（此阶段内部直接用 `torch.nn.functional.scaled_dot_product_attention` + causal mask）
- [ ] `python/zsgl/models/qwen3.py`：q_norm / k_norm、GQA
- [ ] `python/zsgl/models/weight.py`：safetensors 加载，合并 `q/k/v_proj` → `qkv_proj`、`gate/up_proj` → `gate_up_proj`；支持 dummy weight
- [ ] `examples/naive_generate.py`：tokenize → 循环 forward 全序列 → argmax → detokenize

**参考**
- mini-sglang：`models/qwen3.py`, `models/utils.py`, `models/config.py`, `models/weight.py`, `layers/*.py`
- z2s：`part2/第3章_前向与生成.md`, `part2/第3章_前向与生成_代码.md`；概念回顾 `part1/第1章_LLM入门.md`, `part1/第2章_推理入门.md`

**验收**
- [ ] `tests/models/test_qwen3_forward.py`（gpu）：Qwen3-0.6B，bf16，同一 prompt 的 logits 与 HF `max abs diff` < 2e-2（fp32 下 < 1e-3）
- [ ] `tests/models/test_qwen3_generate.py`（gpu）：5 个 prompt、greedy、64 token，token 序列与 HF `generate(do_sample=False)` 完全一致
- [ ] `tests/layers/test_rotary.py`、`test_norm.py`（CPU）：与 HF 对应模块数值对齐

**依赖**：S0。

---

### Stage 2 — KV Cache 与 Sampler：从 O(n²) 到 O(n)

- [ ] 完成

**目标**：把 prefill / decode 分开，decode 只算 1 个新 token 并复用历史 K/V；加入完整采样参数。对应 z2s 第 4 章。

**要做**
- [ ] `python/zsgl/core.py`：`SamplingParams`（temperature、top_k、top_p、max_tokens、ignore_eos）、`Req`（input_ids、cached_len、device_len、output 等）
- [ ] `python/zsgl/kvcache/base.py` + `mha_pool.py`：按层分配 `[num_layers, 2, num_tokens, kv_heads, head_dim]` 的 K/V buffer；此阶段单请求、连续分配
- [ ] `layers/attention.py`：写入新 K/V（`store`），读取历史 K/V 做 attention（torch 参考实现）
- [ ] `python/zsgl/engine/sample.py`：greedy 走 `argmax`；非 greedy 先写 torch 版 top-k/top-p，再加 FlashInfer `sampling.*` 路径（保留 torch 版作 oracle）

**参考**
- mini-sglang：`core.py`, `kvcache/base.py`, `kvcache/mha_pool.py`, `engine/sample.py`
- z2s：`part2/第4章_KVCache优化.md`, `part2/第4章_KVCache优化_代码.md`, `part1/第4章_推理的核心数据结构入门.md`

**验收**
- [ ] greedy 输出与 S1 朴素版、HF 完全一致（复用 S1 的测试 prompt）
- [ ] `tests/engine/test_sampler.py`：固定 seed 下 top-k=1 等价 greedy；top-p 采样分布统计检验（CPU torch 版 vs FlashInfer 版，gpu）
- [ ] 小 benchmark：生成 512 token，记录 TPOT；相比 S1 朴素版 decode 每步耗时不随长度线性增长（写进 `docs/bench_log.md`）

**依赖**：S1。

---

### Stage 3 — HTTP 服务、并发与流式返回

- [ ] 完成

**目标**：让引擎可以通过 HTTP 被多个客户端使用：请求隔离、SSE 流式、客户端断开时取消。此阶段仍是单进程（engine 在后台线程 / 协程中逐个处理请求），多进程拆分留到 S11。对应 z2s 第 5 章。

**要做**
- [ ] `python/zsgl/server/api_server.py`（FastAPI + uvicorn）：`/generate`、`/v1/chat/completions`（`stream=true/false`）、`/v1/models`
- [ ] 按 uid 隔离请求状态：每个请求一个 `asyncio.Queue`，后台 loop 产出 token 后分发
- [ ] 流式断连检测 → abort，释放该请求资源
- [ ] `python/zsgl/server/args.py`：`--model`、`--host`、`--port`、`--dtype`
- [ ] `python -m zsgl --model ...` 入口

**参考**
- mini-sglang：`server/api_server.py`（`FrontendManager`, `stream_with_cancellation`, `abort_user`）、`server/args.py`
- z2s：`part2/第5章_HTTP服务与并发.md`, `part2/第5章_HTTP服务与并发_代码.md`；`part2/第2章_一个请求的旅程*.md`

**验收**
- [ ] `tests/server/test_api.py`：用 `openai` Python client 打 `/v1/chat/completions`，stream 与 non-stream 结果一致（greedy）
- [ ] 并发 8 个请求互不串流（每个请求的输出等于单独发送时的输出）
- [ ] 流式中途断开后，服务端日志显示 abort，后续请求正常

**依赖**：S2。

---

### Stage 4 — Continuous Batching 与 Scheduler

- [ ] 完成

**目标**：多个请求在同一个 batch 里跑，请求可以在任意 step 加入 / 退出 batch。引入 `Batch` / `Context` / attention 后端接口，以及离线 `LLM.generate`。对应 z2s 第 6 章。

**要做**
- [ ] `core.py`：`Batch`（reqs、phase=prefill/decode、input_ids、positions、out_loc）、`Context`（全局 page_table、当前 batch、attn backend）
- [ ] `python/zsgl/scheduler/table.py`：`TableManager`，为每个 running req 分配一行 `page_table`（req → token slot 映射）
- [ ] `python/zsgl/scheduler/cache.py`：token 粒度（page_size=1）的 free-list 分配 / 释放
- [ ] `python/zsgl/scheduler/prefill.py`：`PrefillManager` + `PrefillAdder`（按 token budget、可用 slot、可用 KV 三种约束接入）
- [ ] `python/zsgl/scheduler/decode.py`：`DecodeManager`（保留还需生成的请求）
- [ ] `python/zsgl/scheduler/scheduler.py`：`normal_loop`：接收 → 组批（prefill 优先，否则 decode）→ forward → 处理结果 / 释放资源
- [ ] `python/zsgl/attention/base.py`：`BaseAttnBackend`（`prepare_metadata`、`forward`）；先实现 `torch` 参考后端（varlen，逐请求循环即可）
- [ ] `python/zsgl/engine/engine.py`：`Engine.forward_batch(batch, sampling_args)`
- [ ] `python/zsgl/llm/llm.py`：`LLM(model_path).generate(prompts, sampling_params)`（离线，直接驱动 Scheduler）
- [ ] S3 的 API server 改为向 Scheduler 投递请求

**参考**
- mini-sglang：`core.py`, `scheduler/scheduler.py`, `scheduler/prefill.py`, `scheduler/decode.py`, `scheduler/table.py`, `scheduler/cache.py`, `engine/engine.py`, `attention/base.py`, `llm/llm.py`, `tests/core/test_scheduler.py`
- z2s：`part2/第6章_ContinuousBatching与调度.md`, `part2/第6章_ContinuousBatching与调度_代码.md`

**验收**
- [ ] `tests/scheduler/test_scheduler.py`（CPU，dummy engine）：A/B/C 三请求的加入、退出顺序与 z2s 第 6 章手算例子一致；完成的请求不会再被调度；资源全部归还
- [ ] `tests/llm/test_batch_equivalence.py`（gpu）：32 个不同长度 prompt 一起 `generate`（greedy），每条输出与单独生成一致
- [ ] `benchmark/offline/bench.py`（照抄 mini-sglang 设定：256 seq、输入/输出 100–1024 随机、`ignore_eos`）能跑完并输出 tok/s，写入 `docs/bench_log.md`（此时用 torch 后端，数值仅作基线）

**依赖**：S2（S3 为可选的集成点）。

---

### Stage 5 — Paged KV Cache 与显存管理

- [ ] 完成

**目标**：KV 按 page 分配，page 数由显存剩余量推算；消除内外部碎片带来的并发上限。对应 z2s 第 7 章。

**要做**
- [ ] `scheduler/cache.py`：`allocate_paged` / `_free` / `_page_to_token`，支持 `page_size > 1`
- [ ] `engine/engine.py::_determine_num_pages`：加载模型后测剩余显存 × `--memory-ratio` → `num_pages`；支持 `--num-pages` 覆盖
- [ ] `kvcache/naive_cache.py`：`NaiveCacheManager`（不做前缀复用，`--cache naive`）
- [ ] `check_integrity()`：free + used == total，供测试调用
- [ ] CLI：`--page-size`、`--num-pages`、`--memory-ratio`、`--max-running-requests`、`--max-seq-len-override`

**参考**
- mini-sglang：`scheduler/cache.py`, `kvcache/naive_cache.py`, `kvcache/__init__.py`, `engine/engine.py`, `tests/core/test_cache_allocate.py`
- z2s：`part2/第7章_PagedKVCache与显存管理.md`

**验收**
- [ ] 移植 / 改写 mini-sglang `tests/core/test_cache_allocate.py` 的场景：分配始终 page 对齐、连续分配不重叠、page→token 展开正确、`check_integrity` 通过
- [ ] page_size ∈ {1, 16, 64} 时，S4 的 batch 等价性测试全部通过
- [ ] 5090 上 Qwen3-0.6B 启动日志打印 `num_pages` 与 KV 显存占用；`max_running_requests=256` 时 bench.py 不 OOM

**依赖**：S4。

---

### Stage 6 — Chunked Prefill

- [ ] 完成

**目标**：超长 prompt 被切成多块 prefill，限制单步 token 数与峰值显存，减少长 prefill 对 decode 的阻塞。对应 z2s 第 6 章"分块 Prefill"一节。

**要做**
- [ ] `scheduler/prefill.py`：`ChunkedReq`（未 prefill 完的请求不采样、不进入 decode）；`PrefillAdder` 按 `--max-prefill-length` 预算切块
- [ ] Scheduler 在下一轮继续调度未完成的 chunk

**参考**
- mini-sglang：`scheduler/prefill.py`, `docs/features.md#chunked-prefill`
- z2s：`part2/第6章_ContinuousBatching与调度.md`（图 6-7）；Sarathi-Serve 论文

**验收**
- [ ] `tests/scheduler/test_chunked_prefill.py`（CPU）：8k token prompt + `max_prefill_length=512` → 恰好 16 个 chunk，中间 chunk 不产生输出 token
- [ ] gpu：chunk size ∈ {128, 512, 2048, ∞} 时 greedy 输出完全一致
- [ ] 记录峰值显存（`torch.cuda.max_memory_allocated`）随 chunk size 下降

**依赖**：S5。

---

### Stage 7 — RadixAttention 与 Prefix Cache

- [ ] 完成

**目标**：用 radix tree 管理 KV，跨请求复用共享前缀，LRU 驱逐未被锁定的叶子。对应 z2s 第 8 章。

**要做**
- [ ] `python/zsgl/kvcache/radix_cache.py`：`RadixTreeNode`（压缩路径、`split_at`、引用计数、访问时间）、`match_prefix`、`insert_prefix`、`lock_handle`、`evict`、`check_integrity`；page_size > 1 时按 page 对齐的 key
- [ ] `scheduler/cache.py`：`match_req`、`cache_req(finished=...)`，分配失败时触发 evict
- [ ] `--cache radix|naive`，默认 radix

**参考**
- mini-sglang：`kvcache/radix_cache.py`, `kvcache/base.py`, `scheduler/cache.py`, `scheduler/prefill.py::_try_allocate_one`
- z2s：`part2/第8章_RadixAttention与前缀缓存.md`, `part2/第8章_RadixAttention与前缀缓存_代码.md`
- SGLang：`python/sglang/srt/mem_cache/radix_cache.py`（对照）

**验收**
- [ ] `tests/kvcache/test_radix_cache.py`（CPU）：插入 / 分裂 / 多级分支与 z2s 图 8-2～8-4 一致；locked 节点不被驱逐；驱逐后 `check_integrity` 通过；随机操作 fuzz 1000 轮
- [ ] gpu：共享 1k token system prompt 的 64 个请求，开 radix 与 `--cache naive` 输出一致；prefill token 数下降 ≥ 90%；TTFT 明显下降（记录到 bench log）

**依赖**：S5（S6 建议先完成，因为 chunked 请求与 cache 插入有交互）。

---

### Stage 8 — 高性能 Attention 后端：FlashInfer / FlashAttention / Hybrid

- [ ] 完成

**目标**：用真正的 paged attention kernel 替换 torch 参考后端；支持 prefill / decode 使用不同后端。对应 z2s Part III 第 1 章。

**要做**
- [ ] `python/zsgl/attention/fi.py`：FlashInfer `BatchPrefillWithPagedKVCacheWrapper` / `BatchDecodeWithPagedKVCacheWrapper`，plan / run 分离
- [ ] `python/zsgl/attention/fa.py`：`sgl_kernel.flash_attn.flash_attn_with_kvcache`（FA3，仅 SM90 可用）
- [ ] `python/zsgl/attention/trtllm.py`：FlashInfer 中的 trtllm-gen kernel（仅限其支持的架构）
- [ ] `attention/__init__.py`：Registry + `HybridBackend`，`--attn fa,fi` 语法；`auto` 选择逻辑
- [ ] 保留 `torch` 后端作 oracle

**参考**
- mini-sglang：`attention/base.py`, `attention/fi.py`, `attention/fa.py`, `attention/trtllm.py`, `attention/__init__.py`, `engine/engine.py::_adjust_config`
- z2s：`part3/第1章_注意力后端.md`

**硬件注意**：RTX 5090 是 SM120、RTX 4060 是 SM89。mini-sglang 的 `auto` 逻辑是 `is_sm100_supported()`（arch ≥ 10.0）→ `trtllm`，所以在 5090 上会选 trtllm；trtllm-gen kernel 主要面向 SM100 数据中心卡，**需要实测**是否可用，不可用时 zero-sglang 的 `auto` 应在 SM120 / SM89 上回退到 `fi`。FA3 在两张卡上都不可用。

**验收**
- [ ] `tests/attention/test_backends.py`（gpu）：随机 varlen batch + 随机 page table，`fi`（以及当前硬件可用的其他后端）与 torch 后端输出 `max abs diff` < 1e-2（bf16）
- [ ] S4 / S6 / S7 的端到端一致性测试在 `--attn fi` 下全部通过
- [ ] bench.py 吞吐相比 S5（torch 后端）显著提升，记录到 bench log

**依赖**：S5。

---

### Stage 9 — CUDA Graph

- [ ] 完成

**目标**：decode 阶段 capture / replay CUDA graph，消除 kernel launch 的 CPU 开销。

**要做**
- [ ] `python/zsgl/engine/graph.py`：`GraphRunner`（按 batch size 列表 capture，`pad_batch` 到最近的 graph bs，静态输入 buffer `GraphCaptureBuffer`）
- [ ] attention 后端增加 capture 用的静态 metadata（`attention/utils.py::BaseCaptureData`）
- [ ] 显存预算：capture 前后测显存，日志打印；`--cuda-graph-max-bs`，`0` 表示关闭

**参考**
- mini-sglang：`engine/graph.py`, `attention/utils.py`, `attention/fi.py`（capture 相关方法）, `engine/engine.py`
- z2s：`part4/第2章_Profiling与Trace分析.md`（用 nsys 看 launch gap）

**验收**
- [ ] gpu：开 / 关 CUDA graph 的 greedy 输出完全一致（含 batch size 不在 capture 列表、需要 padding 的情况）
- [ ] 单请求 decode TPOT 在 Qwen3-0.6B 上明显下降（目标：≥ 1.5×，记录 nsys 截图或数值）
- [ ] bench.py 吞吐提升记录到 bench log

**依赖**：S8。

---

### Stage 10 — Overlap Scheduling

- [ ] 完成

**目标**：在 GPU 执行第 N 步时，CPU 同时准备第 N+1 步的 batch 并处理第 N−1 步结果，隐藏调度开销（NanoFlow / SGLang v0.4 的做法）。

**要做**
- [ ] `scheduler/scheduler.py::overlap_loop`：`last_data` 延迟一轮处理；独立 CUDA stream + event 同步；下一步输入直接引用上一步在 GPU 上的输出 token
- [ ] `cache.py::lazy_free_region`：延迟释放，避免 GPU 仍在读的 KV 被提前回收
- [ ] `python/zsgl/env.py`：`ZSGL_DISABLE_OVERLAP_SCHEDULING` 等环境变量（仿 `minisgl/env.py` 的 `EnvVar` 体系）

**参考**
- mini-sglang：`scheduler/scheduler.py`（`overlap_loop`, `_process_last_data`）、`scheduler/cache.py::lazy_free_region`、`env.py`、`docs/features.md#overlap-scheduling`
- SGLang：`python/sglang/srt/managers/scheduler.py` 的 overlap 路径（对照）

**验收**
- [ ] gpu：开 / 关 overlap 的 greedy 输出完全一致（含 abort、chunked prefill、radix 命中混合场景）
- [ ] 每步结束后 `check_integrity` 通过（压力测试 1000 请求）
- [ ] bench.py 吞吐：overlap 开启比关闭高（目标 ≥ 10%，0.6B 小模型上 CPU 开销占比大，收益应最明显）

**依赖**：S9（也可在 S8 之后直接做，但与 CUDA graph 叠加时才有真实收益）。

---

### Stage 11 — 多进程架构：Tokenizer / Detokenizer / Scheduler 拆分

- [ ] 完成

**目标**：把 S3 的单进程服务拆成 API server、tokenizer、detokenizer、scheduler 四类进程，用 ZMQ 传控制消息。对应 z2s 第 2 章（请求旅程）与第 9 章前半。

**要做**
- [ ] `python/zsgl/message/`：`frontend.py`、`tokenizer.py`、`backend.py` 消息类型 + `utils.py` 自动序列化（msgpack）
- [ ] `python/zsgl/utils/mp.py`：ZMQ push/pull、pub/sub 封装（ipc 地址带唯一后缀）
- [ ] `python/zsgl/tokenizer/`：`tokenize.py`（chat template）、`detokenize.py`（增量 detokenize，处理多 token 组成的 UTF-8 字符）、`server.py`（`tokenize_worker`，`--num-tokenizer` 0 表示与 detokenizer 共用进程）
- [ ] `scheduler/io.py`：`SchedulerIOMixin`（单 rank 版本；多 rank 广播留给 S12）
- [ ] `python/zsgl/server/launch.py`：启动 / 关闭全部子进程
- [ ] Interactive shell：`--shell`、`/reset`（`server/api_server.py::shell`、`shell.py`）
- [ ] Online benchmark：`benchmark/online/bench_simple.py` + `python/zsgl/benchmark/client.py`（TTFT / TPOT / 吞吐统计）

**参考**
- mini-sglang：`message/*.py`, `utils/mp.py`, `tokenizer/*.py`, `scheduler/io.py`, `server/launch.py`, `server/api_server.py`, `shell.py`, `tests/misc/test_serialize.py`, `benchmark/client.py`, `benchmark/online/bench_simple.py`
- z2s：`part2/第2章_一个请求的旅程.md`, `part2/第2章_一个请求的旅程_代码.md`, `part2/第9章_多进程与张量并行.md`；`part1/第5章_Benchmark入门.md`

**验收**
- [ ] `tests/message/test_serialize.py`（CPU）：所有消息类型 round-trip
- [ ] `tests/tokenizer/test_detokenize.py`（CPU）：中文 / emoji 增量解码与一次性解码结果一致
- [ ] S3 的 API 测试在多进程模式下全部通过；`--num-tokenizer 0/2` 都可用；Ctrl-C 后无残留进程
- [ ] bench_simple（batch 64、输入 ≤ 8192）跑通并记录 TTFT / TPOT

**依赖**：S3、S4（建议在 S10 之后做，避免 overlap 调试时还要跨进程）。

---

### Stage 12 — Tensor Parallelism

- [ ] 完成

**目标**：一个模型切到多张 GPU 上，每张卡一个 scheduler 进程，rank 0 接收请求并广播。对应 z2s 第 9 章后半。

**要做**
- [ ] `python/zsgl/distributed/`：`info.py`（`DistributedInfo`）、`impl.py`（`all_reduce` / `all_gather`，torch.distributed NCCL 实现）
- [ ] `layers/linear.py`：Column / Row parallel、QKV parallel（kv_heads 不够分时复制）、Vocab parallel embedding + LM head all-gather
- [ ] `models/weight.py::_shard_tensor`：加载时按 rank 分片
- [ ] `scheduler/io.py`：rank 0 收消息后广播给其他 rank（CPU group），rank 0 回复 detokenizer
- [ ] decode batch 中请求顺序在所有 rank 上必须一致（参考 mini-sglang commit `9a91cfa` 修复的问题）
- [ ] `--tp N`

**参考**
- mini-sglang：`distributed/*.py`, `layers/linear.py`, `layers/embedding.py`, `models/weight.py`, `scheduler/io.py`, `engine/engine.py::_init_communication`, `tests/kernel/test_comm.py`
- z2s：`part2/第9章_多进程与张量并行.md`, `part2/第9章_多进程与张量并行_代码.md`；`part3/第4章_横向扩展.md`

**硬件注意**：本机是异构双卡（5090 32GB + 4060 Laptop 8GB，P2P 很可能不可用，NCCL 走 PCIe/SHM）。TP=2 只用来验证**正确性**，不追求性能；显存按小卡算（`--memory-ratio` 要调低）。

**验收**
- [ ] `tests/distributed/test_comm.py`（2 gpu）：all-reduce / all-gather 与单卡结果一致
- [ ] Qwen3-0.6B `--tp 2` 的 greedy 输出与 `--tp 1` 完全一致（bf16 下若因 reduce 顺序出现差异，则要求前 32 token 一致 + logits diff < 5e-2）
- [ ] TP=2 下 abort、radix 命中、chunked prefill 混合压测无死锁

**依赖**：S11（以及 S4–S7 的 scheduler 功能）。

---

### Stage 13 — 自定义 Kernel：KV store / indexing / radix compare / PyNCCL

- [ ] 完成

**目标**：对齐 mini-sglang 自带的几个小 kernel，减少 Python / torch 索引开销与通信开销。

**要做**
- [ ] `python/zsgl/kernel/`：tvm-ffi JIT 加载框架（`utils.py`）
- [ ] `store.cu`：把新 K/V 按 `out_loc` 写入 KV pool（替代 `index_put_`）
- [ ] `index.cu`：embedding / 通用 indexing（含 mask 版本）
- [ ] `radix.cpp`：`fast_compare_key`，radix tree 前缀比较
- [ ] `pynccl.cu` + `distributed/impl.py::PyNCCLDistributedImpl`（`--disable-pynccl` 回退 torch.distributed）
- [ ] `benchmark/perf.py`：kernel 带宽测试

**参考**
- mini-sglang：`kernel/*.py`, `kernel/csrc/**`, `distributed/impl.py`, `benchmark/perf.py`, `tests/kernel/*.py`

**验收**
- [ ] 移植 `tests/kernel/test_store.py`、`test_index.py`、`test_tensor.py`、`test_comm.py`：与 torch 实现逐元素一致
- [ ] `benchmark/perf.py`：store / index kernel 有效带宽 ≥ torch 版本，并接近显存带宽的合理比例（在 5090 上记录数值）
- [ ] 端到端 bench.py 吞吐不低于 S10

**依赖**：S8（store）、S7（radix）、S12（pynccl）。本阶段是性能项，可以与 S14 并行或延后。

---

### Stage 14 — 更多模型：Llama / Qwen2 / Mistral / Qwen3-MoE

- [ ] 完成

**目标**：补齐 mini-sglang 支持的全部模型，包括 MoE。

**要做**
- [ ] `python/zsgl/models/register.py`：按 HF `architectures` 选择模型类
- [ ] `models/llama.py`、`models/qwen2.py`（qkv bias）、`models/mistral.py`
- [ ] `models/qwen3_moe.py` + `layers/moe.py` + `python/zsgl/moe/`：router top-k、`moe_align_block_size`、Triton `fused_moe` kernel（`kernel/triton/fused_moe.py`）、TP 下 expert 权重分片与 stack
- [ ] `--moe-backend`、`--model-source modelscope`（可选）

**参考**
- mini-sglang：`models/register.py`, `models/llama.py`, `models/qwen2.py`, `models/mistral.py`, `models/qwen3_moe.py`, `layers/moe.py`, `moe/*.py`, `kernel/triton/fused_moe.py`, `kernel/moe_impl.py`, `models/weight.py::_get_expert_stack_info`
- z2s：`part3/第4章_横向扩展.md`（EP 概念，仅作背景）

**验收**
- [ ] 每个架构至少一个小模型（如 Qwen2.5-0.5B、Llama-3.2-1B、一个小 Mistral）greedy 64 token 与 HF 一致；模型下载到 `~/models/`
- [ ] Fused MoE kernel 单测：与逐 expert torch 实现一致
- [ ] Qwen3-MoE：5090 显存放得下的最小 MoE 模型端到端一致（若没有合适尺寸，则用 dummy weight + 截断层数验证 kernel 路径）

**依赖**：S1（模型结构）、S12（TP 分片）、S8（后端）。

---

### 完成判定（对齐 mini-sglang）

- [ ] 差距表中所有行变为 done
- [ ] `python -m zsgl --model ~/models/Qwen3-0.6B` 的 CLI 参数集合覆盖 `minisgl/server/args.py`
- [ ] 同一台机器、同一配置下，`benchmark/offline/bench.py` 吞吐达到 mini-sglang 的 ≥ 90%，`bench_simple.py` 的 TTFT / TPOT 不差于 mini-sglang 的 1.1×

## 扩展阶段（超出 mini-sglang，可选）

zero-to-sglang 讲到但 mini-sglang 未实现的内容，作为对齐之后的进阶练习：

- [ ] **E1 Speculative Decoding**：draft + verify、greedy / 随机接受、KV 回滚。参考 `z2s/part2/第10章_投机解码*.md`、SGLang `python/sglang/srt/speculative/`
- [ ] **E2 量化**：FP8 KV cache、W8A8 / W4A16。参考 `z2s/part3/第2章_量化与低精度推理.md`
- [ ] **E3 HiCache**：GPU → CPU 分层 KV 缓存。参考 `z2s/part3/第3章_分层缓存.md`
- [ ] **E4 DP Attention / EP / PP、PD 分离**：参考 `z2s/part3/第4章_横向扩展.md`, `z2s/part3/第5章_PrefillDecode分离.md`

## 测试与 Benchmark 环境

**硬件**
- GPU 0：NVIDIA GeForce RTX 5090（32 GB，SM120 / Blackwell）——主开发卡，所有单卡 benchmark 在这张卡上跑
- GPU 1：NVIDIA GeForce RTX 4060 Laptop（8 GB，SM89 / Ada）——用于 TP=2 正确性测试，以及验证非 Blackwell 架构的后端回退
- 单卡测试固定 `CUDA_VISIBLE_DEVICES=<5090 的编号>`（先用 `nvidia-smi -L` 确认顺序）

**模型**
- 主测试模型：`~/models/Qwen3-0.6B`（本地已存在，bf16 safetensors）
- 其余模型（S14）按需下载到 `~/models/<name>`；测试通过 `ZSGL_TEST_MODEL` 环境变量或 fixture 指定，不在测试里联网下载

**Python 环境**
- 系统 base python 没有 torch；在仓库根目录用 `uv venv --python 3.12` 建独立环境
- 依赖：`torch`（需带 SM120 支持的 CUDA 12.8+ 构建）、`transformers`、`safetensors`、`fastapi`、`uvicorn`、`pyzmq`、`msgpack`、`openai`、`flashinfer-python`（S8 起）、`apache-tvm-ffi`（S13 起）、`sgl_kernel`（仅 FA3，当前硬件用不上）
- 为了做 A/B 对比，另建一个 venv 安装 mini-sglang（`uv pip install -e /home/essie/Desktop/mini-sglang`），**不要修改其源码**

**测试分层**
- `pytest -q tests -m "not gpu"`：纯 CPU（scheduler、cache 分配、radix tree、序列化、detokenize），每次提交必跑
- `pytest -q tests -m gpu`：需要 GPU + 本地模型的端到端一致性测试
- 2-GPU 测试加 `-m multigpu` 单独跑

**Benchmark**
- 离线吞吐：`benchmark/offline/bench.py`，参数与 mini-sglang 一致（256 seq、输入 / 输出长度 100–1024 随机、`ignore_eos=True`、`page_size=256`、`cuda_graph_max_bs=256`）
- 在线：`benchmark/online/bench_simple.py`（batch 64、输入 ≤ 8192）；有余力时用 Qwen trace replay（`bench_qwen.py` 的做法）
- 每个阶段的结果追加到 `docs/bench_log.md`：日期、commit、GPU、模型、配置、tok/s、TTFT/TPOT（p50/p99），并在同一张表里记录 mini-sglang 的同配置数值作对照
