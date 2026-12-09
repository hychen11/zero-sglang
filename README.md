# zero-sglang

A from-scratch, SGLang-aligned LLM inference engine (package `zsgl`). The layout and
class names follow upstream `sglang/srt` so everything maps onto SGLang. See
[ROADMAP.md](ROADMAP.md) for the stage plan. The core algorithms (scheduler core S4, memory
pools S5, chunked prefill S6, radix tree S7a, cache glue S7b) are hand-written by the owner
against red tests; see [OWNER_GUIDE.md](OWNER_GUIDE.md). Everything else, including all
tests and experiments, is agent work.

## Run

```bash
python -m zsgl --model-path ~/models/Qwen3-0.6B             # OpenAI-compatible server on :30000
python -m zsgl --engine scheduler ...                       # once the owner's S4/S5 land
python benchmark/offline/bench.py --engine naive --num-seqs 2 --max-len 32
```

## Setup

```bash
uv venv --python 3.12
uv pip install --torch-backend auto -e ".[dev,model]"   # CUDA torch matching the driver (RTX 5090 needs cu128+)
source .venv/bin/activate
pre-commit install                                      # ruff lint + format on commit
```

The test model defaults to `~/models/Qwen3-0.6B`; override with `ZSGL_TEST_MODEL=/path/to/model`.

## Tests

```bash
pytest -q                                   # everything that can run here; GPU/model tests auto-skip
pytest -q -m "not gpu and not multigpu and not model"   # exactly what CI runs (CPU only)
pytest -q -m gpu                            # GPU + local model tests
pytest -q --run-owner                       # + every owner red test (S4/S5/S6/S7a/S7b)
pytest -q tests/mem_cache --run-radix       # one group: --run-radix/--run-kv/--run-sched/--run-chunked/--run-glue
```

Markers: `gpu`, `multigpu`, `model` skip themselves when the hardware or model is
missing; the owner markers `radix`, `kv`, `sched`, `chunked`, `glue` are skipped unless
enabled (`--run-<name>` / `ZSGL_RUN_<NAME>=1` / `--run-owner`), because they stay red until
the owner's code lands. Once a stage is done its marker is removed from
`OWNER_MARKERS` in `tests/conftest.py` and it joins the default run.

GPU numbering: `nvidia-smi` lists GPUs in PCI order (here 0 = RTX 4060, 1 = RTX 5090)
while CUDA defaults to fastest-first (cuda:0 = RTX 5090). Pin a card with
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index>`.

## Layout

```text
python/zsgl/
  engine_protocol.py        # server <-> engine contract (S3 develops against tests/utils/stub_engine.py)
  managers/                 # scheduler.py, schedule_batch.py, schedule_policy.py (owner core, S4/S6),
                            # naive_engine.py (recompute baseline until S4 lands)
  mem_cache/                # base_prefix_cache.py (interface); owner: memory_pool.py, allocator.py,
                            # chunk_cache.py (S5), radix_cache.py (S7a), common.py (S7b)
  model_executor/           # ModelRunner, ForwardBatch, CUDA graph (S4, S9)
  layers/  layers/attention/  sampling/  models/  model_loader/  configs/
  entrypoints/              # HTTP server, offline Engine (S3, S4)
tests/
  utils/hf_reference.py     # HF-parity harness used by every model-correctness test
  utils/stub_engine.py      # deterministic EngineProtocol implementation
  utils/dummy_runner.py     # KV-checking fake model for CPU scheduler tests
  mem_cache/                # FakeAllocator + S5/S7a/S7b red tests
  managers/                 # S4/S6 red tests (CPU dummy model + GPU Qwen3)
benchmark/
  offline/bench.py          # offline throughput (S4 acceptance)
  experiments/              # experiment scripts (agent-owned, see ROADMAP "实验计划")
  results/                  # experiment reports
```
