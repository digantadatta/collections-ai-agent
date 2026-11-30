"""The pictures of the two callers, Rohit (male voice) and Riya (female voice).

They are drawn by ``scripts/make_caller_pictures.py`` into ``assets/`` and shown on the incoming-call screen and
during the call. If a file is missing the app falls back to a letter avatar, so a missing picture is never fatal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from collector.paths import RESOURCE_DIR

ASSETS_DIR = RESOURCE_DIR / "assets"
_CALLER_BY_GENDER = {"male": "rohit", "female": "riya"}


def caller_key(gender: str) -> str:
    return _CALLER_BY_GENDER.get(gender, "rohit")


def _existing(name: str) -> Optional[Path]:
    path = ASSETS_DIR / name
    return path if path.is_file() else None


def avatar_path(gender: str) -> Optional[Path]:
    """The small round picture (132 px) used in the app."""
    return _existing(f"avatar_{caller_key(gender)}.png")


def picture_path(gender: str) -> Optional[Path]:
    """The full picture with the name card."""
    return _existing(f"caller_{caller_key(gender)}.png")


def video_face_path(gender: str) -> Optional[Path]:
    """The photoreal face for video calls: a generated person who does not exist (scripts/make_video_faces.py)."""
    return _existing(f"video_{caller_key(gender)}.png")


def icon_path() -> Optional[Path]:
    return _existing("app.ico")
