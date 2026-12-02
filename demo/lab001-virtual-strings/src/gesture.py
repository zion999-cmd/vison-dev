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

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import GestureConfig
from .collision import distance


@dataclass
class PinchTracker:
    """Pinch detection, robust to landmark jitter.

    Raw ``dist(thumb_tip, index_tip) / palm_scale`` is noisy: with a palm scale of
    ~40 px, a 5 px landmark wobble moves the ratio by ~0.12, which is the same
    order as the whole pinch range. Real measurements on this machine showed the
    raw ratio jumping between 0.15 (touching) and 1.0 (open) *within one frame*,
    so the raw value is median-filtered over ``pinch_median_window`` frames
    before it is compared with the thresholds. A median (not a mean) keeps the
    edges of a real pinch/release sharp while removing one-frame spikes.
    """

    cfg: GestureConfig
    active: bool = False
    ratio: float = 1.0
    raw_ratio: float = 1.0
    _enter_count: int = 0
    _exit_count: int = 0
    _pinched_frames: int = field(default=0, init=False)
    _history: deque = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=max(1, int(self.cfg.pinch_median_window)))

    def reset_history(self) -> None:
        """Drop the median window: it described a moment we no longer trust."""
        self._history.clear()

    def update(self, thumb_tip: np.ndarray, index_tip: np.ndarray, palm_scale: float) -> str | None:
        """Feed one frame; returns ``"pinch"``, ``"release"`` or ``None``."""
        if palm_scale < self.cfg.palm_scale_min or not np.isfinite(palm_scale):
            # Unreliable palm scale -> pause judgement, keep the current state.
            return None

        self.raw_ratio = distance(thumb_tip, index_tip) / palm_scale
        self._history.append(self.raw_ratio)
        self.ratio = float(np.median(self._history))
        debounce = max(1, int(self.cfg.pinch_debounce_frames))

        # Entering a pinch needs the window to be *consistently* low: with the
        # measured jitter, a median alone still fires when the ratio alternates
        # between "touching" and "open" every other frame. p75 means at least
        # 4 of the 5 samples must be under the threshold, which is what "the
        # fingertips are really together" looks like.
        enter_metric = float(np.percentile(self._history, 75))
        # Leaving a pinch only looks at the recent tail, so an opening hand is
        # not held back by the samples from before the release.
        recent = list(self._history)[-max(1, min(3, len(self._history))):]
        exit_ratio = float(np.median(recent))

        if not self.active:
            if enter_metric < self.cfg.pinch_enter:
                self._enter_count += 1
                if self._enter_count >= debounce:
                    self.active = True
                    self._enter_count = 0
                    self._exit_count = 0
                    return "pinch"
            else:
                self._enter_count = 0
        else:
            if exit_ratio > self.cfg.pinch_exit:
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
