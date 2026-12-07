import logging

import pytest

from zsgl.utils.logger import init_logger
from zsgl.utils.registry import Registry


def test_registry_register_and_lookup():
    reg: Registry[int] = Registry("thing")
    reg.register("a")(1)
    reg.register("b")(2)
    assert reg["a"] == 1
    assert "b" in reg and "c" not in reg
    assert reg.names() == ["a", "b"]
    reg.assert_supported(["a", "b"])


def test_registry_rejects_duplicates_and_unknown():
    reg: Registry[int] = Registry("thing")
    reg.register("a")(1)
    with pytest.raises(KeyError, match="already registered"):
        reg.register("a")(2)
    with pytest.raises(KeyError, match="Unknown thing 'z'"):
        reg["z"]


def test_logger_namespacing():
    assert init_logger("foo").name == "zsgl.foo"
    assert init_logger("zsgl.bar").name == "zsgl.bar"
    assert logging.getLogger("zsgl").handlers
