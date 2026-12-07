"""Shared pytest setup: markers, auto-skips and the test-model fixture.

Markers (declared in pyproject.toml):
- ``gpu``      skipped when CUDA is unavailable
- ``multigpu`` skipped with fewer than two CUDA devices
- ``model``    skipped when the local test model is missing
- ``radix``    S7a red tests; skipped unless ``--run-radix`` or ``ZSGL_RUN_RADIX=1``
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

DEFAULT_TEST_MODEL = "~/models/Qwen3-0.6B"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-radix",
        action="store_true",
        default=False,
        help="run the S7a RadixCache red tests (skipped by default until S7a lands)",
    )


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
    run_radix = config.getoption("--run-radix") or os.environ.get("ZSGL_RUN_RADIX") == "1"
    n_gpu = _cuda_device_count()
    has_model = (test_model_path() / "config.json").is_file()
    for item in items:
        if "radix" in item.keywords and not run_radix:
            item.add_marker(
                pytest.mark.skip(reason="S7a red test: run with --run-radix or ZSGL_RUN_RADIX=1")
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
