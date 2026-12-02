"""Shared test doubles for LAB-001.

Two levels are used:

* :class:`Rig` drives the *real* ``HandMotionTracker`` + ``StringEngine`` from
  synthetic 21-landmark hands, so pinch hysteresis, identity continuity and the
  interaction state machine are all exercised together.
* :func:`make_hand` builds a ``HandInput`` directly for pure geometry tests
  (crossing detection, debounce) where perception is not the subject.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.hand_motion import HandInput, HandMotionTracker, HandState  # noqa: E402
from src.hand_tracker import HandObservation  # noqa: E402
from src.string_engine import StringEngine  # noqa: E402

ASPECT = 720.0 / 1280.0
LABELS = {"L": "Left", "R": "Right"}


@pytest.fixture()
def cfg():
    return load_config(ROOT / "config.yaml")


def landmarks_for(index_world, ratio: float, palm: float, aspect: float = ASPECT) -> np.ndarray:
    """Build 21 canvas-normalised landmarks in world units.

    Thumb tip is placed ``ratio * palm`` to the right of the index tip, so the
    pinch ratio seen by the tracker is exactly ``ratio``.
    """
    index = np.asarray(index_world, dtype=float)
    wrist = index + np.array([0.0, 0.25])
    middle_mcp = wrist + np.array([0.0, -palm])
    thumb = index + np.array([ratio * palm, 0.0])
    pts = np.tile(wrist, (21, 1))
    pts[0] = wrist
    pts[9] = middle_mcp
    pts[4] = thumb
    pts[8] = index
    pts[5] = middle_mcp + np.array([-0.02, -0.01])
    pts[:, 1] /= aspect  # world -> canvas-normalised y
    return pts


class Rig:
    def __init__(self, cfg, aspect: float = ASPECT, seed: int = 0):
        self.cfg = cfg
        self.aspect = aspect
        self.motion = HandMotionTracker(cfg)
        self.engine = StringEngine(cfg, rng=random.Random(seed))
        self.events: list = []
        self.plucks: list = []
        self.inputs: list[HandInput] = []
        self.ts = 0.0

    def step(self, dt: float = 1.0 / 30.0, hands: dict | None = None, obs_override=None):
        """Advance one frame. ``hands`` maps "L"/"R" -> dict(index=(x,y), ratio=..., palm=...)."""
        self.ts += dt
        hands = hands or {}
        if obs_override is not None:
            observations = obs_override
        else:
            observations = []
            for slot, spec in hands.items():
                pts = landmarks_for(
                    spec["index"],
                    spec.get("ratio", 0.0),
                    spec.get("palm", 0.10),
                    self.aspect,
                )
                world = np.column_stack([pts * np.array([1.0, 1.0]) , pts[:, 0] * 0.0])
                observations.append(
                    HandObservation(
                        label=LABELS[slot], score=0.95, landmarks_norm=pts, world_landmarks=world
                    )
                )
        inputs = self.motion.update(
            observations, self.ts, dt, self.aspect, editing_hands=self.engine.active_edits
        )
        result = self.engine.update(inputs, self.ts, dt)
        self.inputs = inputs
        self.events.extend(result.events)
        self.plucks.extend(result.plucks)
        return result

    def hold(self, frames: int, dt: float = 1.0 / 30.0, **hands):
        results = []
        for _ in range(frames):
            results.append(self.step(dt=dt, hands=hands))
        return results

    def hold_hands(self, frames: int, hands: dict, dt: float = 1.0 / 30.0):
        results = []
        for _ in range(frames):
            results.append(self.step(dt=dt, hands=hands))
        return results

    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]


def make_hand(
    hand_id: str = "L",
    index_tip=(0.5, 0.5),
    prev_index_tip=None,
    dt: float = 1.0 / 30.0,
    velocity=None,
    pinch_active: bool = False,
    pinch_event: str | None = None,
    valid: bool = True,
    measurement_valid: bool = True,
    pinch_confident: bool | None = None,
    pinch_phase: str | None = None,
    lost: bool = False,
    samples: int = 5,
    landmarks=None,
) -> HandInput:
    index = np.asarray(index_tip, dtype=float)
    prev = None if prev_index_tip is None else np.asarray(prev_index_tip, dtype=float)
    if velocity is None:
        velocity = np.zeros(2) if prev is None else (index - prev) / max(dt, 1e-6)
    return HandInput(
        hand_id=hand_id,
        label=LABELS.get(hand_id, "Left"),
        observed=not lost,
        valid=valid,
        lost=lost,
        recovered=False,
        pinch_active=pinch_active,
        pinch_event=pinch_event,
        pinch_ratio=0.2 if pinch_active else 1.0,
        pinch_center=index.copy(),
        index_tip=index.copy(),
        prev_index_tip=prev,
        velocity=np.asarray(velocity, dtype=float),
        dt=dt,
        state=HandState.LOST if lost else (HandState.PINCHED if pinch_active else HandState.FREE),
        samples_since_transition=samples,
        landmarks=None if landmarks is None else np.asarray(landmarks, dtype=float),
        pinch_confident=pinch_active if pinch_confident is None else pinch_confident,
        measurement_valid=measurement_valid,
        pinch_phase=pinch_phase or ("PINCHED" if pinch_active else "OPEN"),
        pinch_raw=0.2 if pinch_active else 1.0,
    )


def add_string(engine: StringEngine, p0, p1, cfg, ts: float = 0.0):
    """Inject a string directly (geometry tests only)."""
    from src.string_engine import VString

    string = VString(
        id=engine._next_id,
        p0=np.asarray(p0, dtype=float),
        p1=np.asarray(p1, dtype=float),
        color=engine._pick_color(),
        created_ts=ts,
    )
    engine._next_id += 1
    engine.strings.append(string)
    return string
