"""Storage paths with compatibility for the original local milestone."""
from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    configured = os.environ.get("SHUTTLESTANCE_DATA_DIR") or os.environ.get("RALLYSCOPE_DATA_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    current = Path.home() / ".shuttlestance"
    legacy = Path.home() / ".rallyscope"
    # Keep existing installations readable; do not move or delete user analysis.
    if not current.exists() and legacy.exists():
        return legacy.resolve()
    return current.resolve()
