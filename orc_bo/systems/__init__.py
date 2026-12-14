from __future__ import annotations

from ..config import AppConfig
from .base import System
from .orc import orc_system

__all__ = ["System", "build_system", "orc_system"]


def build_system(config: AppConfig) -> System:
    name = getattr(config, "system", "orc")
    if name == "orc":
        return orc_system(architecture=config.bo.architecture)
    if name == "membrane":
        from .membrane import membrane_system

        return membrane_system(config)
    raise ValueError(f"Unknown system {name!r}; expected 'orc' or 'membrane'")
