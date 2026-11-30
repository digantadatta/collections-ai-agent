"""How the video call looks: the quality of a mobile video call, and now and then a short bad-connection moment.

Only the picture is ever degraded, never the sound: amounts, dates and the disclosure must always be heard. The
"AI" mark is drawn after everything else, so no effect can blur or hide it.
"""

from __future__ import annotations

import io
import random
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

SIZE = (384, 480)                     # a phone-sized picture, like a mobile video call
LABEL = "AI"                          # small, but always there: the face is not a real person
_GOOD_QUALITY, _BAD_QUALITY = 58, 14  # JPEG quality, standing in for a video codec's bitrate


class Connection:
    """Decides, by the call's clock, when the connection is bad. Seconds in, (level, frozen) out; level 0 is fine.

    A dip comes every 25-60 s, never in the first 12 s, lasts 1.2-3 s, and fades in and out. Some dips freeze the
    picture for a moment. The same seed gives the same call, which keeps it testable."""

    FIRST_AFTER_S, GAP_S, LASTS_S, FREEZE_S = 12.0, (25.0, 60.0), (1.2, 3.0), (0.25, 0.8)

    def __init__(self, seed: Optional[int] = None, enabled: bool = True):
        self._rng = random.Random(seed)
        self.enabled = enabled
        self._plan: list[tuple[float, float, float, float, float]] = []   # start, end, strength, freeze start, freeze end
        self._until = self.FIRST_AFTER_S - self.GAP_S[0] / 2

    def _extend(self, t: float) -> None:
        while self._until <= t:
            start = max(self.FIRST_AFTER_S, self._until + self._rng.uniform(*self.GAP_S))
            end = start + self._rng.uniform(*self.LASTS_S)
            freeze_at = freeze_end = -1.0
            if self._rng.random() < 0.5:
                freeze_at = start + self._rng.uniform(0.3, 0.6)
                freeze_end = min(end, freeze_at + self._rng.uniform(*self.FREEZE_S))
            self._plan.append((start, end, self._rng.uniform(0.6, 1.0), freeze_at, freeze_end))
            self._until = end

    def at(self, t: float) -> tuple[float, bool]:
        if not self.enabled:
            return 0.0, False
        self._extend(t)
        for start, end, strength, freeze_at, freeze_end in reversed(self._plan):
            if start <= t < end:
                ramp = min(1.0, (t - start) / 0.25, (end - t) / 0.4)
                return strength * max(0.0, ramp), freeze_at <= t < freeze_end
        return 0.0, False


def _codec(image: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=quality, subsampling=2)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Fill the frame, cropping the sides, with the face kept in the upper middle."""
    scale = max(size[0] / image.width, size[1] / image.height)
    w, h = round(image.width * scale), round(image.height * scale)
    left, top = (w - size[0]) // 2, (h - size[1]) // 3
    box = (left / scale, top / scale, (left + size[0]) / scale, (top + size[1]) / scale)
    return image.resize(size, Image.Resampling.BILINEAR, box=box)


_font: Optional[ImageFont.ImageFont] = None


def _label(image: Image.Image) -> None:
    global _font
    if _font is None:
        _font = ImageFont.load_default(15)
    draw = ImageDraw.Draw(image, "RGBA")
    left, top, right, bottom = draw.textbbox((0, 0), LABEL, font=_font)
    w, h = right - left, bottom - top
    x, y = 12, image.height - h - 24
    draw.rounded_rectangle((x - 4, y - 6, x + w + 12, y + h + 8), radius=9, fill=(0, 0, 0, 170))
    draw.text((x + 4 - left, y - top), LABEL, font=_font, fill=(255, 255, 255, 255))


def call_picture(frame: Image.Image, level: float = 0.0) -> Image.Image:
    """One frame as the customer sees it. level 0 = a good mobile connection, 1 = as bad as it gets."""
    picture = _cover(frame, SIZE)
    level = max(0.0, min(1.0, level))
    if level > 0.05:
        shrink = 1.0 + 3.2 * level
        small = picture.resize((max(1, int(SIZE[0] / shrink)), max(1, int(SIZE[1] / shrink))), Image.Resampling.BILINEAR)
        quality = int(_GOOD_QUALITY + (_BAD_QUALITY - _GOOD_QUALITY) * level)
        picture = _codec(small, quality).resize(SIZE, Image.Resampling.BILINEAR)
    else:
        picture = _codec(picture, _GOOD_QUALITY)
    _label(picture)
    return picture
