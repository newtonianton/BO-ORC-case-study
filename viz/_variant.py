"""Resolve repo root and packaged data paths for the visualisation suite.

Historically the repo kept ``nested/`` and ``joint/`` as sibling trees and selected one via
``ORC_BO_VARIANT``. Both architectures now live in the single root ``orc_bo/`` package
(selected at runtime by ``ORC_BO_ARCHITECTURE``), so this module simply puts ``REPO_ROOT`` on
``sys.path`` and exports ``DATA_DIR``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VARIANT = os.environ.get("ORC_BO_ARCHITECTURE", os.environ.get("ORC_BO_VARIANT", "nested"))
VARIANT_ROOT = REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "orc_bo" / "data"
