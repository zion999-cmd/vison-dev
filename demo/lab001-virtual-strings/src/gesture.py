"""Pinch perception: independent measurements, explicit evidence, named phases.

Why not a threshold on a smoothed ratio
---------------------------------------
The previous build smoothed the raw ratio with a median window and compared the
median with a threshold. Real measurements showed the raw ratio on this machine
jumping between ~0.15 and ~1.0 *between frames* (a ~40 px palm plus a few px of
landmark wobble is already ~0.12 of ratio), so no threshold on a median is
stable, and the median lag also leaked into endpoint geometry.

R02 asks for evidence-based state, so the decision is now an explicit **count**
over a short window of *raw* samples:

* enter  : at least ``enter_evidence`` of the last ``enter_window`` raw ratios
           are below ``pinch_enter``
* exit   : at least ``exit_evidence`` of the last ``exit_window`` raw ratios are
           above ``pinch_exit``
* warm-up: no transition before ``warmup_samples`` valid samples, so a hand that
           appears already pinched does not fire on the first frame
* the filtered (median) ratio is kept **for display only** — decisions never use
  it, so it cannot lag into geometry.

Measurement validity is separate from the confirmation state (R02 §2.2): a
sample can be invalid (malformed/non-finite geometry, palm too small, 3D mode
without world landmarks, stale data) while ``confirmed`` stays as it was. Invalid
samples never enter the evidence windows, never move endpoints and never cause a
release.

Two measurement spaces are computed on every sample and reported separately:

* ``screen2d`` — thumb/index distance divided by wrist→middle-MCP distance, both
  in world units (screen pixels / screen width, y already aspect-corrected)
* ``world3d``  — the same ratio in MediaPipe's metric landmark space (metres)

``world3d`` is a monocular estimate, not measured contact; it is only a candidate
signal. In ``world3d`` mode a missing world landmark set makes the sample
*invalid* — there is deliberately no silent fallback to 2D.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .config import GestureConfig

THUMB_TIP = 4
INDEX_TIP = 8
WRIST = 0
MIDDLE_MCP = 9
THUMB_JOINTS = (2, 3, 4)
INDEX_JOINTS = (5, 6, 7)

PHASE_INVALID = "invalid"


class PinchPhase(str, Enum):
    """Logical phases. PINCHED is a *held pose*, not a continuing motion."""

    INVALID = "invalid"
    OPEN = "open"
    CLOSING = "closing"
    PINCHED = "pinched"
    OPENING = "opening"


@dataclass
class PinchFeatures:
    """All measurable pinch features for one hand on one frame."""

    ts: float
    space: str
    ratio: float | None
    palm: float | None
    ratio_2d: float | None
    palm_2d: float | None
    ratio_3d: float | None
    palm_3d: float | None
    closing_velocity: float | None  # ratio units / s, negative = closing
    thumb_angle_deg: float | None
    index_angle_deg: float | None
    valid: bool
    reason: str  # "ok" | "no_world" | "nonfinite" | "palm_too_small" | "no_landmarks"

    def as_log_record(self) -> dict:
        """JSON-safe record. Missing values stay null — never stale values."""
        def num(value, nd=4):
            return None if value is None else round(float(value), nd)

        return {
            "ts": round(float(self.ts), 4),
            "space": self.space,
            "ratio": num(self.ratio),
            "palm": num(self.palm),
            "ratio_2d": num(self.ratio_2d),
            "palm_2d": num(self.palm_2d),
            "ratio_3d": num(self.ratio_3d),
            "palm_3d": num(self.palm_3d),
            "closing_velocity": num(self.closing_velocity),
            "thumb_angle_deg": num(self.thumb_angle_deg, 2),
            "index_angle_deg": num(self.index_angle_deg, 2),
            "valid": bool(self.valid),
            "reason": self.reason,
        }


@dataclass
class PinchMeasurement:
    """Result of feeding one sample into a :class:`PinchDetector`."""

    phase: PinchPhase
    confirmed: bool
    event: str | None  # "pinch" | "release" | None
    ratio: float | None  # filtered, display only
    raw: float | None
    strength: float | None  # 0..1 geometric closeness (display / debug)
    strength_smoothed: float | None  # low-latency EMA, display only
    evidence: int
    window: int
    evidence_age_s: float  # age of the oldest sample backing the decision
    valid: bool
    reason: str
    confidence_ok: bool  # current raw geometry supports a pinch
    stale_s: float

    @property
    def state_label(self) -> str:
        """Explicit gauge state used by the renderer (R02 §6)."""
        if not self.valid:
            return "INVALID"
        if self.confirmed and self.confidence_ok:
            return "PINCHED"
        if self.confirmed:
            return "PINCHED?"
        if self.phase == PinchPhase.CLOSING:
            return "CLOSING"
        if self.phase == PinchPhase.OPENING:
            return "OPENING"
        return "OPEN"


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return None
    cos = float(np.dot(a, b) / (na * nb))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def joint_angle(landmarks: np.ndarray, joints: tuple[int, int, int]) -> float | None:
    """Angle at the middle joint, e.g. thumb IP (2-3-4) or index PIP (5-6-7)."""
    a, b, c = (np.asarray(landmarks[j], dtype=float) for j in joints)
    return _angle_deg(a - b, c - b)


def extract_features(
    cfg: GestureConfig,
    ts: float,
    screen_landmarks: np.ndarray | None,
    world_landmarks: np.ndarray | None,
    previous: PinchFeatures | None = None,
) -> PinchFeatures:
    """Compute both measurement spaces, angles and closing velocity.

    ``screen_landmarks`` are world-unit 2D points (screen pixels / screen width,
    y already multiplied by the aspect ratio), ``world_landmarks`` are the
    model's metric (metres) estimate or ``None``.
    """
    ratio_2d = palm_2d = ratio_3d = palm_3d = None
    thumb_angle = index_angle = None
    reason = "ok"

    if screen_landmarks is not None:
        pts = np.asarray(screen_landmarks, dtype=float)
        if pts.shape[0] >= 21 and np.all(np.isfinite(pts[:, :2])):
            palm_2d = float(np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP]))
            if palm_2d > 1e-9:
                ratio_2d = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP]) / palm_2d)
            thumb_angle = joint_angle(pts, THUMB_JOINTS)
            index_angle = joint_angle(pts, INDEX_JOINTS)
        else:
            reason = "nonfinite"

    if world_landmarks is not None:
        w = np.asarray(world_landmarks, dtype=float)
        if w.shape[0] >= 21 and np.all(np.isfinite(w[:, :3])):
            palm_3d = float(np.linalg.norm(w[WRIST] - w[MIDDLE_MCP]))
            if palm_3d > 1e-9:
                ratio_3d = float(np.linalg.norm(w[THUMB_TIP] - w[INDEX_TIP]) / palm_3d)
            if thumb_angle is None:
                thumb_angle = joint_angle(w, THUMB_JOINTS)
            if index_angle is None:
                index_angle = joint_angle(w, INDEX_JOINTS)
        elif reason == "ok":
            reason = "nonfinite"

    space = cfg.pinch_space
    if space == "world3d":
        if world_landmarks is None:
            # No silent fallback: in this mode a missing world frame is unusable.
            return PinchFeatures(ts, space, None, None, ratio_2d, palm_2d, None, None,
                                 None, thumb_angle, index_angle, False, "no_world")
        ratio, palm = ratio_3d, palm_3d
        palm_min = cfg.palm_scale_min_m
    else:
        ratio, palm = ratio_2d, palm_2d
        palm_min = cfg.palm_scale_min

    velocity = None
    if (
        previous is not None
        and previous.ratio is not None
        and ratio is not None
        and previous.valid
        and 0.0 < ts - previous.ts <= cfg.max_feature_gap_s
    ):
        velocity = (ratio - previous.ratio) / (ts - previous.ts)

    valid = reason == "ok" and ratio is not None and palm is not None and palm >= palm_min
    if not valid and reason == "ok":
        reason = "palm_too_small" if (palm is not None and palm < palm_min) else "no_landmarks"

    return PinchFeatures(
        ts=ts,
        space=space,
        ratio=ratio,
        palm=palm,
        ratio_2d=ratio_2d,
        palm_2d=palm_2d,
        ratio_3d=ratio_3d,
        palm_3d=palm_3d,
        closing_velocity=velocity,
        thumb_angle_deg=thumb_angle,
        index_angle_deg=index_angle,
        valid=valid,
        reason=reason,
    )


@dataclass
class PinchDetector:
    """Per-hand pinch state machine with explicit evidence counting."""

    cfg: GestureConfig
    hand_id: str = "?"
    confirmed: bool = False
    phase: PinchPhase = PinchPhase.OPEN
    ratio: float | None = None  # filtered, display only
    raw: float | None = None
    strength: float | None = None
    strength_smoothed: float | None = None
    _samples: deque = field(default=None, repr=False)  # (ts, ratio) pairs
    _strength_ema: float | None = None
    _last_valid_ts: float | None = None
    _last_release_ts: float | None = None
    _warmup: int = 0
    _evidence: int = 0
    _window: int = 0

    def __post_init__(self) -> None:
        horizon = max(self.cfg.enter_window_s, self.cfg.exit_window_s)
        # keep enough samples to cover the longer time window at 60 FPS
        self._samples = deque(maxlen=max(16, int(horizon * 60) + 2))

    # ------------------------------------------------------------ strength
    def _strength_of(self, raw: float | None) -> float | None:
        """0..1 geometric closeness, clamped at both ends of the dead band."""
        if raw is None:
            return None
        span = max(1e-6, self.cfg.pinch_exit - self.cfg.pinch_enter)
        return float(np.clip((self.cfg.pinch_exit - raw) / span, 0.0, 1.0))

    def _update_strength(self, raw: float | None) -> None:
        self.strength = self._strength_of(raw)
        if self.strength is None:
            return
        alpha = float(np.clip(self.cfg.strength_smoothing, 0.05, 1.0))
        if self._strength_ema is None:
            self._strength_ema = self.strength
        else:
            self._strength_ema += alpha * (self.strength - self._strength_ema)
        self.strength_smoothed = float(np.clip(self._strength_ema, 0.0, 1.0))

    # ------------------------------------------------------------------ state
    def reset(self, reason: str) -> None:
        """Drop the evidence window on a discontinuity.

        ``confirmed`` is intentionally *retained*: the recovery policy needs to
        know the hand was pinching before tracking dropped, so that a hand that
        comes back open is cancelled rather than treated as an observed release.
        """
        self._samples.clear()
        self._warmup = 0
        self._evidence = 0
        self._window = 0
        self._strength_ema = None
        self.phase = PinchPhase.PINCHED if self.confirmed else PinchPhase.OPEN

    def force_release(self, ts: float | None = None) -> None:
        """Drop a held pinch *without* reporting an observed release.

        Used for the recovery path: a hand that returns already open was never
        observed opening, so no release event may be synthesised.
        """
        self.confirmed = False
        self._samples.clear()
        self._warmup = 0
        self._evidence = 0
        self._window = 0
        self._strength_ema = None
        self._last_release_ts = ts
        self.phase = PinchPhase.OPEN

    # ----------------------------------------------------------------- update
    def update(self, features: PinchFeatures) -> PinchMeasurement:
        if not features.valid:
            stale = 0.0
            if self._last_valid_ts is not None:
                stale = max(0.0, features.ts - self._last_valid_ts)
            return PinchMeasurement(
                phase=PinchPhase.INVALID,
                confirmed=self.confirmed,
                event=None,
                ratio=None,  # never present a stale number as live
                raw=features.ratio,
                strength=None,
                strength_smoothed=None,
                evidence=self._evidence,
                window=self._window,
                evidence_age_s=0.0,
                valid=False,
                reason=features.reason,
                confidence_ok=False,
                stale_s=stale,
            )

        self._last_valid_ts = features.ts
        self._warmup += 1
        self.raw = float(features.ratio)
        self._samples.append((features.ts, self.raw))
        self.ratio = float(np.median([r for _t, r in self._samples]))
        self._update_strength(self.raw)

        cfg = self.cfg
        enter_samples = [
            (t, r) for t, r in self._samples if features.ts - t <= cfg.enter_window_s
        ]
        exit_samples = [
            (t, r) for t, r in self._samples if features.ts - t <= cfg.exit_window_s
        ]
        # a tracking gap must not contribute stale evidence
        enter_samples = [(t, r) for t, r in enter_samples if features.ts - t <= cfg.max_sample_gap_s]
        exit_samples = [(t, r) for t, r in exit_samples if features.ts - t <= cfg.max_sample_gap_s]

        below = sum(1 for _t, r in enter_samples if r < cfg.pinch_enter)
        above = sum(1 for _t, r in exit_samples if r > cfg.pinch_exit)
        enter_fraction = below / len(enter_samples) if enter_samples else 0.0
        exit_fraction = above / len(exit_samples) if exit_samples else 0.0

        event: str | None = None
        deciding = exit_samples if self.confirmed else enter_samples
        self._window = len(deciding)
        self._evidence = above if self.confirmed else below
        evidence_age = 0.0 if not deciding else features.ts - deciding[0][0]

        if self._warmup >= max(1, cfg.warmup_samples):
            if not self.confirmed:
                if len(enter_samples) >= cfg.enter_min_samples and enter_fraction >= cfg.enter_fraction:
                    self.confirmed = True
                    event = "pinch"
            else:
                if len(exit_samples) >= cfg.exit_min_samples and exit_fraction >= cfg.exit_fraction:
                    self.confirmed = False
                    self._last_release_ts = features.ts
                    event = "release"

        if self.confirmed:
            self.phase = PinchPhase.PINCHED
        else:
            velocity = features.closing_velocity
            opening_recently = (
                self._last_release_ts is not None
                and features.ts - self._last_release_ts <= cfg.opening_window_s
            )
            if velocity is not None and velocity < 0 and self.raw < cfg.pinch_enter * cfg.closing_ratio_span:
                self.phase = PinchPhase.CLOSING
            elif opening_recently:
                self.phase = PinchPhase.OPENING
            else:
                self.phase = PinchPhase.OPEN

        return PinchMeasurement(
            phase=self.phase,
            confirmed=self.confirmed,
            event=event,
            ratio=self.ratio,
            raw=self.raw,
            strength=self.strength,
            strength_smoothed=self.strength_smoothed,
            evidence=self._evidence,
            window=self._window,
            evidence_age_s=round(float(evidence_age), 4),
            valid=True,
            reason="ok",
            confidence_ok=bool(self.confirmed and self.raw <= cfg.pinch_exit),
            stale_s=0.0,
        )
