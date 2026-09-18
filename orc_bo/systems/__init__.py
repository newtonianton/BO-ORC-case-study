"""Case-study systems (the pipeline/problem seam). See :mod:`orc_bo.systems.base`."""
from __future__ import annotations

from ..config import AppConfig
from .base import System
from .orc import orc_system

__all__ = ["System", "build_system", "orc_system"]


def build_system(config: AppConfig) -> System:
    """Resolve the configured case study (``config.system`` / ``ORC_BO_SYSTEM``)."""
    name = getattr(config, "system", "orc")
    if name == "orc":
        return orc_system()
    if name == "membrane":
        from .membrane import membrane_system  # imported on demand; ORC runs never touch it

        return membrane_system(config)
    raise ValueError(f"Unknown system {name!r}; expected 'orc' or 'membrane'")
