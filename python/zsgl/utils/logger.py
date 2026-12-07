"""Logging setup shared by all zsgl modules."""

from __future__ import annotations

import logging
import os

_FORMAT = "[%(asctime)s %(levelname)s %(name)s] %(message)s"
_configured = False


def init_logger(name: str) -> logging.Logger:
    """Return a ``zsgl.*`` logger; the level comes from ``ZSGL_LOG_LEVEL`` (default INFO)."""
    global _configured
    if not _configured:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
        root = logging.getLogger("zsgl")
        root.addHandler(handler)
        root.setLevel(os.environ.get("ZSGL_LOG_LEVEL", "INFO").upper())
        root.propagate = False
        _configured = True
    if not name.startswith("zsgl"):
        name = f"zsgl.{name}"
    return logging.getLogger(name)
