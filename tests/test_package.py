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
]


def test_version():
    assert isinstance(zsgl.__version__, str)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_import(name):
    importlib.import_module(name)


def test_main_reports_not_implemented(capsys):
    from zsgl.__main__ import main

    assert main([]) == 1
    assert "Stage 3" in capsys.readouterr().err
