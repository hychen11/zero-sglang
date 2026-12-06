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
| 👤 me | 核心代码，owner 亲手写（学习的重点，agent 不代写，只做 review 和补测试） |
| 🤖 agent | 交给 agent 写；owner 负责 review 和验收 |

此外，**所有 Stage 的测试脚本、benchmark 脚本、以及对 owner 代码的 review 都由 agent 负责**。agent 在 owner 的 Stage 里只允许新增 `tests/`、`benchmark/` 下的文件和提 review 意见，不改 owner 写的实现。

## 当前状态（2026-12-06）

zero-sglang 目前**还没有任何推理引擎代码**，仓库里只有学习资料：

| 路径 | 内容 |
|---|---|
| `sglang-omni-learning/docs/` | sglang-omni 的架构、请求 trace、scheduler deep dive、通信、Qwen3-Omni pipeline 等阅读笔记 |
| `sglang-omni-learning/explorer/` | 基于 Vite + React 的交互式代码浏览器（独立运行） |
| `ROADMAP.md` | 本文件 |

没有 Python 包、没有 `pyproject.toml`、没有测试。Stage 0 从搭建包结构和测试基线开始；`sglang-omni-learning/` 保持不动。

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

日历从 2026-12-07（周一）开始。

```text
            Mon            Tue–Wed            Thu–Fri               Weekend
W1 12/07  S0 🤖(day 1)    S1 👤 forward      S2 👤 KV cache+sampler  buffer / S1–S2 收尾
          S3 🤖 server（对 StubEngine 开发，与 S1–S2 并行）
W2 12/14  S4 👤 continuous batching + scheduler（Mon–Wed）
                            S5 👤 paged KV（Thu）   S7 👤 radix cache（Fri–Sun）
          S6 🤖 chunked prefill（S4 合入后开始）
W3 12/21  🤖 S8 FlashInfer 后端 → S9 CUDA graph → S10 overlap
          🤖 S11 多进程（可与 S8 并行）→ S12 TP
          👤 review 每个 agent PR；W3 后半开始读 SGLang、搭 dev env、找 issue
之后     S13 🤖、S14 🤖、扩展阶段 E1–E4（可选）
```

| 周 | 👤 owner | 🤖 agent | 周末验收点 |
|---|---|---|---|
| W1（12/07–12/13） | S1 Qwen3 forward + naive gen；S2 KV cache + sampler | S0（day 1）；S3 HTTP server（先对 `StubEngine`，S2 完成后接真引擎）；为 S1/S2 写 HF 对比测试；review owner 代码 | `python -m zsgl` 能起服务，单请求 greedy 输出与 HF 一致，stream 正常 |
| W2（12/14–12/20） | S4 Scheduler + continuous batching；S5 paged KV + 显存；S7 radix cache | S6 chunked prefill（S4 合入后）；scheduler/cache/radix 的 CPU 单测与 fuzz；offline bench 脚本；review | **Part A 完成**：多请求 batch 等价性测试通过，radix 命中测试通过，bench.py 跑通 |
| W3（12/21–12/27） | review S8–S12；开始 SGLang dev env、读 upstream 对应模块、挑 issue | S8 → S9 → S10；S11 → S12 | Part B 主体（S8–S12）合入，bench 数值写入 `docs/bench_log.md` |
| 之后 | SGLang 贡献 | S13、S14、扩展阶段（可选） | 对齐 mini-sglang 的完成判定 |

### 哪里偏紧（实话）

- **W2 是最紧的一周**。S4 是整个项目 bug 最密集的地方（请求进出 batch、资源归还、prefill/decode 切换），S5、S7 又都要改 S4 的分配路径；三者压在 5–7 天里只有在**全职投入**时才现实。建议：S4 先用 page_size=1 跑通，S5 只做"page_size>1 + 显存推算"这一件事；如果周日 S7 没完，把 S7 顺延到 W3 前两天，agent 的 S8 不受影响（S8 只依赖 S5）。
- **W3 的瓶颈是 review，不是写代码**。五个 agent Stage 同周落地，owner 每天要 review 1–2 个 PR，同时还想开始 SGLang；实际很可能只有 S8/S9/S11 能认真 review 完。S10（overlap）和 S12（TP）最容易藏隐蔽 bug，若 review 带宽不够，宁可顺延到第 4 周，也不要未经 review 合入。
- **硬件风险**：S8 在 RTX 5090（SM120）上的后端可用性需要实测（见 S8）；S12 的 TP=2 在异构双卡（5090 + 4060 Laptop 8GB）上只能验证正确性，NCCL 初始化本身可能就要折腾。
- **W3 跨圣诞节**（12/24–12/25），按实际可用天数估算。
- 结论：**Part A 三周内很有把握；Part B 的 S8/S9/S11 三周内可以完成；S10/S12 有 50% 概率滑到第 4 周**。这不影响"第 3 周开始接触 SGLang"，因为 owner 的手写部分在 W2 就结束了。

---

## 依赖关系总览

```text
Part A（最小 SGLang）                               Part B（对齐 mini-sglang）
S0🤖 ─ S1👤 ─ S2👤 ─┬─ S3🤖（W1 对 StubEngine）
                    └─ S4👤 ─ S5👤 ─ S7👤
                         │     ├──────── S6🤖（需要 S4 的 PrefillAdder；S5 后再验 page_size>1）
                         │     └──────── S8🤖 ─ S9🤖 ─ S10🤖
                         └─ S3 + S4 ──── S11🤖 ─ S12🤖
                                         S8 + S7 + S12 ─ S13🤖（W3 之后）
                                         S1 + S12 + S8 ─ S14🤖（W3 之后）
```

---

# Part A — 最小 SGLang（S0–S5 + S7）

完成 Part A 后，zero-sglang 是一个**单卡、单进程、torch 参考 attention、带 continuous batching + paged KV + radix cache + HTTP 服务**的最小 SGLang。它对应 SGLang 里 `Scheduler` / `ScheduleBatch` / `ReqToTokenPool` / `RadixCache` / `ModelRunner` 这条主干。

### Stage 0 — 项目骨架与测试基线 🤖 agent · W1 Day 1

- [ ] 完成

**目标**：让代码可安装、可 import，给后续每个阶段一条固定的测试命令。

**要做**
- [ ] `pyproject.toml`（`package-dir = {"" = "python"}`，依赖分组 `dev`、`gpu`；版本约束参照 mini-sglang 的 `torch<2.10`、`transformers>=4.56,<=4.57.3`，但 torch 需选带 SM120 的 CUDA 12.8+ 构建）
- [ ] 按上面的"命名与目录约定"建空包：`python/zsgl/{managers,mem_cache,model_executor,layers/attention,sampling,models,entrypoints,utils}/__init__.py`
- [ ] `python/zsgl/utils/logger.py`、`python/zsgl/utils/registry.py`
- [ ] `tests/conftest.py`：注册 `gpu` / `multigpu` marker，无 CUDA 自动 skip；`qwen3_path` fixture（默认 `~/models/Qwen3-0.6B`，`ZSGL_TEST_MODEL` 可覆盖）
- [ ] `tests/utils/hf_reference.py`：给定 prompt 返回 HF greedy token 序列和 logits（后续所有一致性测试共用）
- [ ] pre-commit（ruff + black，行宽 100），与 SGLang 的 pre-commit 习惯一致
- [ ] `.gitignore` 加 Python / venv / cache 条目（保留 explorer 的 node 条目）

**参考**：mini-sglang `pyproject.toml`、`utils/logger.py`、`utils/registry.py`；zero_vllm `ROADMAP.md` M0；SGLang `.pre-commit-config.yaml`。

**验收**
```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
python -c "import zsgl"
pytest -q tests
```

**依赖**：无。

---

### Stage 1 — 第一个 200 行：Qwen3 前向与朴素生成 👤 me · W1 Tue–Wed

- [ ] 完成

**目标**：手写 Qwen3 的完整前向，用"每步重算全部历史"的朴素循环生成文本，输出与 HF 一致。对应 z2s 第 3 章。

**要做（owner）**
- [ ] `zsgl/configs/model_config.py`：从 HF `config.json` 解析（hidden、heads、kv_heads、head_dim、rope_theta、tie_word_embeddings）
- [ ] `zsgl/layers/`：`vocab_parallel_embedding.py`（Embedding + `ParallelLMHead`，支持 tied weight；此阶段不切分）、`layernorm.py`（`RMSNorm`）、`rotary_embedding.py`、`activation.py`（`SiluAndMul`）、`linear.py`（`QKVParallelLinear`、`MergedColumnParallelLinear`、`RowParallelLinear`，先不做 TP，但保留合并投影接口）
- [ ] `zsgl/layers/radix_attention.py::RadixAttention`：此阶段内部直接用 `scaled_dot_product_attention` + causal mask
- [ ] `zsgl/models/qwen3.py`：`Qwen3ForCausalLM`，q_norm / k_norm、GQA
- [ ] `zsgl/model_loader/weight_utils.py`：safetensors 加载，`q/k/v_proj → qkv_proj`、`gate/up_proj → gate_up_proj`；dummy weight
- [ ] `examples/naive_generate.py`

**agent 负责**：`tests/models/test_qwen3_forward.py`、`test_qwen3_generate.py`、`tests/layers/test_rotary.py`、`test_layernorm.py`；review。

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

### Stage 2 — KV Cache 与 Sampler：从 O(n²) 到 O(n) 👤 me · W1 Thu–Fri

- [ ] 完成

**目标**：prefill / decode 分开，decode 只算 1 个新 token 并复用历史 K/V；加入完整采样参数。对应 z2s 第 4 章。

**要做（owner）**
- [ ] `zsgl/sampling/sampling_params.py::SamplingParams`（temperature、top_k、top_p、max_new_tokens、ignore_eos、stop_token_ids；字段名跟 SGLang 一致）
- [ ] `zsgl/managers/schedule_batch.py::Req`（rid、origin_input_ids、output_ids、sampling_params、finished()）
- [ ] `zsgl/mem_cache/memory_pool.py::MHATokenToKVPool`：按层 `k_buffer[layer] / v_buffer[layer]`，`get_kv_buffer(layer_id)`、`set_kv_buffer(layer, loc, k, v)`；此阶段单请求、连续分配
- [ ] `RadixAttention` 改为：写新 K/V → 读历史 K/V 做 attention（torch 参考实现）
- [ ] `zsgl/layers/sampler.py::Sampler`：greedy 走 `argmax`；非 greedy 先写 torch 版 top-k/top-p
- [ ] **对外接口**（S3 依赖）：`zsgl/engine_protocol.py` 中的 `EngineProtocol`：`add_request(req: Req)`、`step() -> list[StepOutput(rid, token_id, finished)]`、`abort(rid)`、`has_unfinished()`；S2 用单请求顺序执行实现它

**agent 负责**：FlashInfer `sampling.*` 路径（作为 `Sampler` 的可选实现，torch 版保留作 oracle）；`tests/layers/test_sampler.py`；TPOT 小 benchmark；review。

**参考**
- mini-sglang：`minisgl/core.py`, `kvcache/base.py`, `kvcache/mha_pool.py`, `engine/sample.py`
- SGLang：`srt/sampling/sampling_params.py::SamplingParams`、`srt/sampling/sampling_batch_info.py`、`srt/layers/sampler.py::Sampler`、`srt/mem_cache/memory_pool.py::KVCache` / `MHATokenToKVPool`（只看 `get_kv_buffer` / `set_kv_buffer`）、`srt/managers/schedule_batch.py::Req`（只看构造函数和 `check_finished`）
- z2s：`part2/第4章_KVCache优化.md`, `part2/第4章_KVCache优化_代码.md`, `part1/第4章_推理的核心数据结构入门.md`

**验收**
- [ ] greedy 输出与 S1 朴素版、HF 完全一致
- [ ] 固定 seed 下 top-k=1 等价 greedy；top-p 分布统计检验（torch vs FlashInfer）
- [ ] 生成 512 token，decode 每步耗时不随长度线性增长（写入 `docs/bench_log.md`）

**依赖**：S1。

---

### Stage 3 — HTTP 服务、并发与流式返回 🤖 agent · W1（与 S1–S2 并行）

- [ ] 完成

**目标**：通过 HTTP 服务多个客户端：请求隔离、SSE 流式、断连取消。单进程（engine 在后台线程跑 `step()` 循环），多进程拆分留给 S11。对应 z2s 第 5 章。

**需要 owner 的接口**：S2 定义的 `EngineProtocol`（`add_request` / `step` / `abort` / `has_unfinished`）。在 S2 完成前，agent 先写 `tests/utils/stub_engine.py::StubEngine`（每步回显固定 token、可配置延迟）实现同一接口并据此开发；S2 合入后切到真引擎，S4 合入后再切到 `Scheduler`（S4 必须继续实现 `EngineProtocol`）。**如果 owner 想改接口，先改 `engine_protocol.py` 再通知 agent。**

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

### Stage 4 — Continuous Batching 与 Scheduler 👤 me · W2 Mon–Wed

- [ ] 完成

**目标**：多个请求同 batch 运行，可在任意 step 加入 / 退出。引入 `ScheduleBatch` / `ForwardBatch` / `AttentionBackend` 接口和离线 `Engine.generate`。对应 z2s 第 6 章。

**要做（owner）**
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

**agent 负责**：`tests/managers/test_scheduler.py`（CPU，dummy model）、`tests/test_batch_equivalence.py`（gpu）、`benchmark/offline/bench.py`；review（重点：资源是否在所有退出路径上归还）。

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

### Stage 5 — Paged KV Cache 与显存管理 👤 me · W2 Thu

- [ ] 完成

**目标**：KV 按 page 分配，page 数由剩余显存推算；消除碎片带来的并发上限。对应 z2s 第 7 章。

**要做（owner）**
- [ ] `zsgl/mem_cache/allocator.py::PagedTokenToKVPoolAllocator`：`alloc_extend` / `alloc_decode` / `free`，page 对齐，`page_size > 1`
- [ ] `ModelRunner` 显存 profiling：加载模型后测剩余显存 × `--mem-fraction-static` → `max_total_num_tokens`；`--max-total-tokens` 覆盖（参数 / 属性名对齐 SGLang）
- [ ] `zsgl/mem_cache/chunk_cache.py::ChunkCache`：不做前缀复用的 `BasePrefixCache` 实现（对应 SGLang `--disable-radix-cache` / mini-sglang `--cache naive`）
- [ ] `check_integrity()`：free + used == total
- [ ] CLI：`--page-size`、`--mem-fraction-static`、`--max-total-tokens`、`--max-running-requests`、`--context-length`

**agent 负责**：移植 mini-sglang `tests/core/test_cache_allocate.py` 场景到 `tests/mem_cache/test_allocator.py`；review。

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

### Stage 7 — RadixAttention 与 Prefix Cache 👤 me · W2 Fri–Sun

- [ ] 完成

> 编号保持 7；它属于 Part A，在 S6（agent）之外由 owner 并行完成。

**目标**：用 radix tree 管理 KV，跨请求复用共享前缀，LRU 驱逐未锁定叶子。对应 z2s 第 8 章。

**要做（owner）**
- [ ] `zsgl/mem_cache/radix_cache.py`：`TreeNode`（children、key、value、`lock_ref`、`last_access_time`）、`RadixCache.match_prefix`、`insert`、`inc_lock_ref` / `dec_lock_ref`、`evict`，以及请求结束 / chunk 结束时把 KV 写回树的 `cache_finished_req` / `cache_unfinished_req`；page_size > 1 时 key 按 page 对齐。前五个方法名与当前 SGLang 一致；后两个是 SGLang 早期版本的名字（mini-sglang 用 `cache_req(finished=...)`），当前 upstream 已重构为 `BasePrefixCache.checkpoint(req, up_to=...)` / `finish(handle, outcome)`，读 upstream 时注意对应
- [ ] `PrefillAdder` / `Scheduler`：接入前 `match_prefix`，分配失败触发 `evict`
- [ ] `--disable-radix-cache` 切到 S5 的 `ChunkCache`

**agent 负责**：`tests/mem_cache/test_radix_cache.py`（含 1000 轮随机 fuzz）、共享前缀 TTFT benchmark；review（重点：`lock_ref` 平衡、evict 只动叶子）。

**参考**
- mini-sglang：`minisgl/kvcache/radix_cache.py`, `kvcache/base.py`, `scheduler/cache.py`, `scheduler/prefill.py::_try_allocate_one`
- SGLang：`srt/mem_cache/radix_cache.py`（`RadixKey`, `TreeNode`, `RadixCache`）、`srt/mem_cache/base_prefix_cache.py`、`srt/mem_cache/evict_policy.py`、`srt/managers/schedule_policy.py`（cache-aware 策略 `CacheAwarePolicy`）；测试可参考 `test/registered/unit/mem_cache/`
- z2s：`part2/第8章_RadixAttention与前缀缓存.md`, `part2/第8章_RadixAttention与前缀缓存_代码.md`

**验收**
- [ ] 插入 / 分裂 / 多级分支与 z2s 图 8-2～8-4 一致；locked 节点不被驱逐；驱逐后 `check_integrity` 通过；fuzz 1000 轮
- [ ] 共享 1k token system prompt 的 64 个请求：开 radix 与 `--disable-radix-cache` 输出一致；prefill token 数下降 ≥ 90%；TTFT 明显下降

**依赖**：S5。

### Part A 完成判定

- [ ] S0–S5、S7 全部打勾
- [ ] `python -m zsgl --model-path ~/models/Qwen3-0.6B` 启动后，`openai` client 并发 32 请求、stream 正常、输出与 HF 一致
- [ ] 能对照"命名与目录约定"表，口头讲清 SGLang 里一个请求从 `TokenizerManager` 到 `Scheduler.run_batch` 再回来的路径（为 contribution 做准备）

---

# Part B — 对齐 mini-sglang（S6、S8–S14）

全部 🤖 agent。owner 的角色是 review + 验收；每个 Stage 的 PR 描述里必须写清楚它依赖的 owner 接口有没有被改动。

### Stage 6 — Chunked Prefill 🤖 agent · W2（S4 合入后）

- [ ] 完成

**需要 owner 的接口**（S4）：`PrefillAdder`（token budget 逻辑）、`Req` 的 `prefix_indices` / `extend_input_len` / `fill_ids`、`Scheduler.get_new_batch_prefill()` 和 `process_batch_result()` 的边界。S5 合入后再补 page_size > 1 的测试；S7 合入后补与 radix 交互（`cache_unfinished_req`）的测试。

**目标**：长 prompt 切块 prefill，限制单步 token 数与峰值显存。

**要做**
- [ ] `Scheduler.chunked_req`：未 prefill 完的请求不采样、不进 decode，下一轮继续
- [ ] `PrefillAdder` 按 `--chunked-prefill-size`（SGLang 参数名）切块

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

**需要 owner 的接口**（S4/S5）：`AttentionBackend` 三个方法签名；`ForwardBatch` 的 `forward_mode`、`seq_lens`、`req_pool_indices`、`out_cache_loc`、`extend_prefix_lens`、`extend_seq_lens`；`ReqToTokenPool.req_to_token`；`MHATokenToKVPool.get_kv_buffer` / `set_kv_buffer`；page_size。

**目标**：用 paged attention kernel 替换 torch 参考后端；prefill / decode 可用不同后端。对应 z2s Part III 第 1 章。

**要做**
- [ ] `zsgl/layers/attention/flashinfer_backend.py`：`BatchPrefillWithPagedKVCacheWrapper` / `BatchDecodeWithPagedKVCacheWrapper`，plan / run 分离
- [ ] `flashattention_backend.py`（FA3 仅 SM90；在本机只能写好代码 + 跳过测试）
- [ ] `trtllm_mha_backend.py`
- [ ] `attention_registry.py` + hybrid（prefill / decode 分开选，`--attention-backend` / `--prefill-attention-backend` / `--decode-attention-backend`，SGLang 参数名）
- [ ] 保留 `torch_native` 作 oracle

**参考**
- mini-sglang：`minisgl/attention/base.py`, `attention/fi.py`, `attention/fa.py`, `attention/trtllm.py`, `attention/__init__.py`, `engine/engine.py::_adjust_config`
- SGLang：`srt/layers/attention/base_attn_backend.py`、`flashinfer_backend.py`、`flashattention_backend.py`、`trtllm_mha_backend.py`、`triton_backend.py`、`torch_native_backend.py`、`attention_registry.py`；架构判断 `srt/utils/device.py::is_sm120_supported` / `is_blackwell_supported`
- z2s：`part3/第1章_注意力后端.md`

**硬件注意**：RTX 5090 = SM120，RTX 4060 = SM89。mini-sglang 的 `auto` 判断是 arch ≥ 10.0 → `trtllm`，所以在 5090 上会选 trtllm。而 SGLang upstream 的 `trtllm_mha_backend.py` 注释写明 **SM120 走 `trtllm_fmha_v2_prefill` + XQA decode，SM100 才走 TRTLLM-GEN**；`flashattention_backend.py` 也有 SM120 专用的 FA4 路径。所以：(1) 先在 5090 上实测 FlashInfer（`fi`）作为默认；(2) trtllm 在 SM120 上按 upstream 的分支选 kernel；(3) 实测结果写进 `docs/bench_log.md`——这本身就是一个潜在的 upstream 贡献点（见文末）。

**验收**
- [ ] 随机 varlen batch + 随机 page table：`fi`（及当前硬件可用的其他后端）与 torch 后端 `max abs diff` < 1e-2（bf16）
- [ ] S4 / S6 / S7 的端到端一致性测试在 `fi` 下全部通过
- [ ] bench.py 吞吐相比 Part A（torch 后端）显著提升

**依赖**：S5。

---

### Stage 9 — CUDA Graph 🤖 agent · W3

- [ ] 完成

**需要 owner 的接口**：`ModelRunner.forward` 的 decode 路径能接受固定形状输入（`input_ids`、`positions`、`out_cache_loc` 由外部 buffer 提供）；S8 的后端需提供 `init_cuda_graph_state(max_bs, max_num_tokens)` 以及 capture / replay 时各一个 metadata 初始化方法（`init_cuda_graph_state` 与 SGLang `AttentionBackend` 同名；capture / replay 两个方法在 upstream 已多次重命名，以 `base_attn_backend.py` 当前版本为准）。

**要做**
- [ ] `zsgl/model_executor/cuda_graph_runner.py::CudaGraphRunner`：按 bs 列表 capture、`can_run`、pad 到最近 bs、replay；`--cuda-graph-max-bs`、`--disable-decode-cuda-graph`（SGLang 已把 `--disable-cuda-graph` 标为旧名）
- [ ] capture 前后显存日志

**参考**
- mini-sglang：`minisgl/engine/graph.py`, `attention/utils.py`, `attention/fi.py`
- SGLang：`srt/model_executor/runner/decode_cuda_graph_runner.py::DecodeCudaGraphRunner`、`runner/base_cuda_graph_runner.py`、`flashinfer_backend.py` 中的 cuda graph metadata 方法
- z2s：`part4/第2章_Profiling与Trace分析.md`（nsys 看 launch gap）

**验收**
- [ ] 开 / 关 CUDA graph greedy 输出一致（含需要 padding 的 bs）
- [ ] 单请求 decode TPOT 下降 ≥ 1.5×（Qwen3-0.6B，5090）
- [ ] bench.py 吞吐提升记入 bench log

**依赖**：S8。

---

### Stage 10 — Overlap Scheduling 🤖 agent · W3（可能滑到 W4）

- [ ] 完成

**需要 owner 的接口**：S4 `Scheduler` 的 `get_next_batch_to_run` / `run_batch` / `process_batch_result` 三段式边界；allocator 的 `free` 能延迟执行。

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

**需要 owner 的接口**：`Scheduler` 的 `recv_requests()` 入口与 `process_batch_result()` 产出（rid、新 token ids、finished、finish reason）；`Req` 构造参数。S3 的 server 改为对接 `TokenizerManager`。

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

**需要 owner 的接口**：S1 的 `linear.py` 三个 parallel linear 类和 `vocab_parallel_embedding.py`（agent 在其中补 TP 切分逻辑，需 owner review）；S4 的 `Scheduler` 在多 rank 下行为一致（decode batch 内请求顺序必须在所有 rank 上相同，参考 mini-sglang commit `9a91cfa`）。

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

**需要 owner 的接口**：`MHATokenToKVPool.set_kv_buffer`（替换内部实现，不改签名）；`RadixCache` 的 key 比较函数（抽成可替换的函数）。

**要做**：tvm-ffi JIT 加载框架；`store.cu`（按 `out_cache_loc` 写 KV）；`index.cu`；`radix.cpp::fast_compare_key`；PyNCCL（`--disable-pynccl` 回退）；kernel 带宽 benchmark。

**参考**
- mini-sglang：`minisgl/kernel/*.py`, `kernel/csrc/**`, `distributed/impl.py`, `benchmark/perf.py`, `tests/kernel/*.py`
- SGLang：`docs/docs/developer_guide/development_jit_kernel_guide.mdx`；`srt/distributed/` 下的 pynccl 相关实现

**验收**：移植 `tests/kernel/*` 与 torch 逐元素一致；kernel 带宽 ≥ torch 版；端到端吞吐不低于 S10。

**依赖**：S8、S7、S12。

---

### Stage 14 — 更多模型：Llama / Qwen2 / Mistral / Qwen3-MoE 🤖 agent · 三周之后（可选）

- [ ] 完成

**需要 owner 的接口**：S1 的 layers 与 `Qwen3ForCausalLM` 结构（新模型复用同一套 layer）；权重加载的合并规则。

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
- 在线：`benchmark/online/bench_simple.py`（batch 64、输入 ≤ 8192）；之后可用 SGLang 的 `python -m sglang.benchmark`（`docs/docs/developer_guide/bench_serving.mdx`）对 zsgl 的 OpenAI 接口压测，顺便熟悉 SGLang 的 benchmark 工具
- 结果写入 `docs/bench_log.md`：日期、commit、GPU、模型、配置、tok/s、TTFT/TPOT（p50/p99），同表记录 mini-sglang（以及 SGLang）同配置数值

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
| 2 | **Radix cache / prefix cache** | S7 | `srt/mem_cache/radix_cache.py`、`base_prefix_cache.py`、`evict_policy.py`；测试 `test/registered/unit/mem_cache/` | 补边界测试（page_size > 1 的 key 对齐、lock_ref 平衡、evict 只动叶子）；小的正确性 fix |
| 3 | **Memory pool / allocator** | S2、S5 | `srt/mem_cache/memory_pool.py`（`ReqToTokenPool`, `MHATokenToKVPool`）、`srt/mem_cache/allocator/{token,paged}.py` | 分配 / 释放路径的单测、`check_integrity` 类诊断工具、显存估算在小显存卡（4060 8GB）上的问题 |
| 4 | **Scheduler / chunked prefill / overlap** | S4、S6、S10 | `srt/managers/scheduler.py`（`get_next_batch_to_run`, `get_new_batch_prefill`, `event_loop_overlap`）、`schedule_policy.py::PrefillAdder`、`overlap_utils.py` | 先读懂再提 `[Test] scheduler: ...`；chunked prefill / abort 交互的边界 bug。注意 `scheduler.py` 很大，改动前先在 issue / Slack 确认方向 |
| 5 | **CUDA graph / benchmark & profiling** | S9、bench log | `srt/model_executor/runner/decode_cuda_graph_runner.py`、`python -m sglang.benchmark`、`docs/docs/developer_guide/benchmark_and_profiling.mdx` | 用 `z2s/part4/第2章_Profiling与Trace分析.md` 的方法在 5090 上做 profiling，复现并定位一个性能 issue |

**建议节奏**：W3 后半 → 环境 + 跑通单测 + 读方向 2/3 的源码并对照自己的实现；第 4 周 → 第一个 `[Test]` 或 `[Fix]` PR（方向 1 或 2 最容易起步）；之后 → 方向 4/5 的较大改动。
