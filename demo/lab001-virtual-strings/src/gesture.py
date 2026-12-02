"""Per-hand pinch detection with hysteresis and debounce.

Pinch distance is normalised by a stable palm scale (wrist -> middle MCP), so it
is invariant to how far the hand is from the camera. Two thresholds are used
(enter < exit) so a pinch hovering at the boundary cannot chatter. A pinch
event is only emitted after ``pinch_debounce_frames`` consecutive valid frames,
and *no* event is emitted at all while the palm scale is unreliable — the
judgement pauses instead of guessing.

There is deliberately no global gesture state here: each hand owns one
:class:`PinchTracker`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import GestureConfig
from .collision import distance


@dataclass
class PinchTracker:
    cfg: GestureConfig
    active: bool = False
    ratio: float = 1.0
    _enter_count: int = 0
    _exit_count: int = 0
    _pinched_frames: int = field(default=0, init=False)

    def update(self, thumb_tip: np.ndarray, index_tip: np.ndarray, palm_scale: float) -> str | None:
        """Feed one frame; returns ``"pinch"``, ``"release"`` or ``None``."""
        if palm_scale < self.cfg.palm_scale_min or not np.isfinite(palm_scale):
            # Unreliable palm scale -> pause judgement, keep the current state.
            return None

        self.ratio = distance(thumb_tip, index_tip) / palm_scale
        debounce = max(1, int(self.cfg.pinch_debounce_frames))

        if not self.active:
            if self.ratio < self.cfg.pinch_enter:
                self._enter_count += 1
                if self._enter_count >= debounce:
                    self.active = True
                    self._enter_count = 0
                    self._exit_count = 0
                    return "pinch"
            else:
                self._enter_count = 0
        else:
            if self.ratio > self.cfg.pinch_exit:
                self._exit_count += 1
                if self._exit_count >= debounce:
                    self.active = False
                    self._enter_count = 0
                    self._exit_count = 0
                    return "release"
            else:
                self._exit_count = 0
        return None


def palm_scale(landmarks: np.ndarray, points: tuple[int, int]) -> float:
    """Distance between two palm landmarks (wrist -> middle MCP by default)."""
    a, b = int(points[0]), int(points[1])
    return distance(landmarks[a], landmarks[b])
