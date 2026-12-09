import importlib

import pytest

import zsgl

SUBPACKAGES = [
    "zsgl.managers",
    "zsgl.mem_cache",
    "zsgl.mem_cache.base_prefix_cache",
    "zsgl.mem_cache.radix_cache",
    "zsgl.model_executor",
    "zsgl.layers",
    "zsgl.layers.attention",
    "zsgl.sampling",
    "zsgl.models",
    "zsgl.entrypoints",
    "zsgl.entrypoints.openai",
    "zsgl.configs",
    "zsgl.model_loader",
    "zsgl.utils.logger",
    "zsgl.utils.registry",
    "zsgl.engine_protocol",
    "zsgl.server_args",
    "zsgl.models.qwen3",
    "zsgl.managers.scheduler",
    "zsgl.managers.naive_engine",
    "zsgl.model_executor.model_runner",
    "zsgl.entrypoints.engine",
]


def test_version():
    assert isinstance(zsgl.__version__, str)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_import(name):
    importlib.import_module(name)


def test_main_help_lists_sglang_flags(capsys):
    from zsgl.__main__ import main

    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for flag in (
        "--model-path",
        "--page-size",
        "--chunked-prefill-size",
        "--disable-radix-cache",
        "--mem-fraction-static",
        "--engine",
    ):
        assert flag in out
