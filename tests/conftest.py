"""Shared pytest setup: markers, auto-skips and the test-model fixture.

Markers (declared in pyproject.toml):
- ``gpu``      skipped when CUDA is unavailable
- ``multigpu`` skipped with fewer than two CUDA devices
- ``model``    skipped when the local test model is missing

Owner red tests (skipped until the owner's code lands; a test runs only when every owner
marker it carries is enabled):

- ``radix``    S7a radix tree           ``--run-radix``    / ``ZSGL_RUN_RADIX=1``
- ``kv``       S5 pools / allocators    ``--run-kv``       / ``ZSGL_RUN_KV=1``
- ``sched``    S4 scheduler             ``--run-sched``    / ``ZSGL_RUN_SCHED=1``
- ``chunked``  S6 chunked prefill       ``--run-chunked``  / ``ZSGL_RUN_CHUNKED=1``
- ``glue``     S7b release / alloc glue ``--run-glue``     / ``ZSGL_RUN_GLUE=1``

``--run-owner`` (or ``ZSGL_RUN_OWNER=1``) enables all of them.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

DEFAULT_TEST_MODEL = "~/models/Qwen3-0.6B"


OWNER_MARKERS = {
    "radix": "S7a radix tree",
    "kv": "S5 memory pools / allocators / ChunkCache",
    "sched": "S4 scheduler",
    "chunked": "S6 chunked prefill",
    "glue": "S7b release_kv_cache / allocation glue",
}


def pytest_addoption(parser: pytest.Parser) -> None:
    for name, what in OWNER_MARKERS.items():
        parser.addoption(
            f"--run-{name}",
            action="store_true",
            default=False,
            help=f"run the {what} red tests (skipped by default until the owner's code lands)",
        )
    parser.addoption(
        "--run-owner", action="store_true", default=False, help="run every owner red test"
    )


def _enabled_owner_markers(config: pytest.Config) -> set[str]:
    if config.getoption("--run-owner") or os.environ.get("ZSGL_RUN_OWNER") == "1":
        return set(OWNER_MARKERS)
    return {
        name
        for name in OWNER_MARKERS
        if config.getoption(f"--run-{name}") or os.environ.get(f"ZSGL_RUN_{name.upper()}") == "1"
    }


def _cuda_device_count() -> int:
    try:
        import torch
    except ImportError:
        return 0
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def test_model_path() -> Path:
    return Path(os.path.expanduser(os.environ.get("ZSGL_TEST_MODEL", DEFAULT_TEST_MODEL)))


test_model_path.__test__ = False  # not a test


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    enabled = _enabled_owner_markers(config)
    n_gpu = _cuda_device_count()
    has_model = (test_model_path() / "config.json").is_file()
    for item in items:
        missing = [m for m in OWNER_MARKERS if m in item.keywords and m not in enabled]
        if missing:
            flags = " ".join(f"--run-{m}" for m in missing)
            item.add_marker(
                pytest.mark.skip(reason=f"owner red test: run with {flags} (or --run-owner)")
            )
        if "gpu" in item.keywords and n_gpu < 1:
            item.add_marker(pytest.mark.skip(reason="needs a CUDA GPU"))
        if "multigpu" in item.keywords and n_gpu < 2:
            item.add_marker(pytest.mark.skip(reason="needs two CUDA GPUs"))
        if "model" in item.keywords and not has_model:
            item.add_marker(pytest.mark.skip(reason=f"test model not found at {test_model_path()}"))


@pytest.fixture(scope="session")
def qwen3_path() -> Path:
    """Local path of the test model (``ZSGL_TEST_MODEL``, default ~/models/Qwen3-0.6B)."""
    path = test_model_path()
    if not (path / "config.json").is_file():
        pytest.skip(f"test model not found at {path}")
    return path
