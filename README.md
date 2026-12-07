# zero-sglang

A from-scratch, SGLang-aligned LLM inference engine (package `zsgl`). The layout and
class names follow upstream `sglang/srt` so everything maps onto SGLang. See
[ROADMAP.md](ROADMAP.md) for the stage plan; only the radix tree (Stage 7a) is
hand-written by the owner, everything else (including all tests and experiments) is
agent work.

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
pytest -q tests/mem_cache --run-radix       # S7a radix tree red tests (or ZSGL_RUN_RADIX=1)
```

Markers: `gpu`, `multigpu`, `model` skip themselves when the hardware or model is
missing; `radix` tests are skipped unless `--run-radix` is given, because they stay
red until the owner implements `python/zsgl/mem_cache/radix_cache.py`. Once S7a is
done, the gate is removed and they join the default run.

GPU numbering: `nvidia-smi` lists GPUs in PCI order (here 0 = RTX 4060, 1 = RTX 5090)
while CUDA defaults to fastest-first (cuda:0 = RTX 5090). Pin a card with
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index>`.

## Layout

```text
python/zsgl/
  engine_protocol.py        # server <-> engine contract (S3 develops against tests/utils/stub_engine.py)
  managers/                 # Scheduler, ScheduleBatch/Req, TokenizerManager ... (S4, S11)
  mem_cache/                # base_prefix_cache.py (interface), radix_cache.py (owner, S7a), pools (S2/S5)
  model_executor/           # ModelRunner, ForwardBatch, CUDA graph (S4, S9)
  layers/  layers/attention/  sampling/  models/  model_loader/  configs/
  entrypoints/              # HTTP server, offline Engine (S3, S4)
tests/
  utils/hf_reference.py     # HF-parity harness used by every model-correctness test
  utils/stub_engine.py      # deterministic EngineProtocol implementation
  mem_cache/                # FakeAllocator + S7a red tests
benchmark/
  experiments/              # experiment scripts (agent-owned, see ROADMAP "实验计划")
  results/                  # experiment reports
```
