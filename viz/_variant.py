"""Select which code variant the visualisation suite imports from.

The runnable code lives in two sibling trees at the repo root:

    nested/   outer BO over chemistry, with a nested inner SCBO over the process
              variables (p_evap, p_cond) solved per candidate.  Every bench tree
              written before the fork came from this architecture.
    joint/    a single BO over (chemicals, process variables); no inner loop.

``ORC_BO_VARIANT`` picks one.  The default is ``nested`` so every existing figure keeps
reproducing without a code edit or an environment variable.

Importing this module puts the chosen tree on ``sys.path``, so ``import orc_bo`` and
``import benchmarks`` resolve to it, and exports ``DATA_DIR`` for the fluid/polymer
libraries -- which are per-variant, since each tree carries its own ``orc_bo/data``.

``REPO_ROOT`` stays the repo root, because ``bench/``, ``viz/`` and ``docs/`` are shared.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

VARIANT = os.environ.get("ORC_BO_VARIANT", "nested")
VARIANT_ROOT = REPO_ROOT / VARIANT

if not (VARIANT_ROOT / "orc_bo").is_dir():
    _available = sorted(
        p.name for p in REPO_ROOT.iterdir() if p.is_dir() and (p / "orc_bo").is_dir()
    )
    raise RuntimeError(
        f"ORC_BO_VARIANT={VARIANT!r} but {VARIANT_ROOT / 'orc_bo'} does not exist. "
        f"Variants available here: {_available or '(none)'}."
    )

if str(VARIANT_ROOT) not in sys.path:
    sys.path.insert(0, str(VARIANT_ROOT))

# Fluid and polymer libraries. Per-variant, not shared: each tree owns its orc_bo/data.
DATA_DIR = VARIANT_ROOT / "orc_bo" / "data"
