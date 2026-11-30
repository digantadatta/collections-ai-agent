"""Where things live, both when run from source and when frozen into an .exe.

APP_DIR      editable files that sit next to the program: config.yaml, data/, models/
RESOURCE_DIR read-only files bundled inside the program: assets/ (caller pictures, icon), defaults/
"""

from __future__ import annotations

import sys
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))

if FROZEN:
    APP_DIR = Path(sys.executable).resolve().parent
    RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))
else:
    APP_DIR = Path(__file__).resolve().parent.parent
    RESOURCE_DIR = APP_DIR


def app_path(relative: str | Path) -> Path:
    """Resolve a path from config against the app folder (absolute paths pass through)."""
    path = Path(relative)
    return path if path.is_absolute() else APP_DIR / path
