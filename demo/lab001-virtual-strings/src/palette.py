"""Color system: golden-angle hue stepping.

Random palette sampling produced near-duplicate colors (two of the eight palette
entries are visually close), so a small number of adjacent creations looked
"the same color". This generator walks the hue circle by the golden angle
(~137.508°), which maximises the minimum hue distance for any prefix length, and
locks saturation/value high so every string stays vivid against a live camera
image.

The color is chosen once at creation and stored on the string: no per-frame
randomisation, and the same value survives preview → commit → edit.
"""

from __future__ import annotations

import colorsys
import random
from dataclasses import dataclass, field

GOLDEN_ANGLE = 137.5077640500378


def hsv_to_bgr(hue_deg: float, sat: float, val: float) -> tuple[int, int, int]:
    """HSV (degrees, 0..1, 0..1) -> OpenCV BGR 8-bit."""
    r, g, b = colorsys.hsv_to_rgb((hue_deg % 360.0) / 360.0, sat, val)
    return (int(round(b * 255)), int(round(g * 255)), int(round(r * 255)))


def bgr_to_hue(color: tuple[int, int, int]) -> float:
    b, g, r = (c / 255.0 for c in color)
    h, _s, _v = colorsys.rgb_to_hsv(r, g, b)
    return h * 360.0


def saturation_of(color: tuple[int, int, int]) -> tuple[float, float]:
    b, g, r = (c / 255.0 for c in color)
    _h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return s, v


@dataclass
class ColorPalette:
    """Deterministic hue walk; seed it for reproducible tests."""

    saturation: float = 0.95
    value: float = 1.0
    golden_angle: float = GOLDEN_ANGLE
    seed: float | None = None  # None -> random start hue
    _index: int = 0
    _start_hue: float = field(default=0.0)

    def __post_init__(self) -> None:
        if self.seed is None:
            self._start_hue = random.random() * 360.0
        else:
            self._start_hue = float(self.seed) % 360.0

    def next_color(self) -> tuple[int, int, int]:
        hue = (self._start_hue + self._index * self.golden_angle) % 360.0
        self._index += 1
        return hsv_to_bgr(hue, self.saturation, self.value)

    def peek(self, n: int = 10) -> list[tuple[int, int, int]]:
        """The next ``n`` colors without advancing (used by tests / docs)."""
        out = []
        for i in range(n):
            hue = (self._start_hue + (self._index + i) * self.golden_angle) % 360.0
            out.append(hsv_to_bgr(hue, self.saturation, self.value))
        return out
