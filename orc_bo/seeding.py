from __future__ import annotations

import os

_UINT32_MAX = 2 ** 32 - 1


def base_seed() -> int:
    raw = os.environ.get("PYTHONHASHSEED") or os.environ.get("JOBACK_SEED") or "0"
    try:
        return int(raw)
    except ValueError:
        return 0


def derive_seed(tag: int) -> int:
    return ((base_seed() * 1_000_003) ^ (tag * 97_911)) % _UINT32_MAX
