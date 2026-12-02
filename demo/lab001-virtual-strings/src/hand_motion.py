"""Hand identity, continuity and per-hand measurement.

Identity is *never* taken from an array index. Each of the two slots is keyed by
the handedness label and validated by positional continuity every frame:

* a large position jump for the same label is an identity discontinuity, not a
  fast hand — evidence is dropped and the hand is paused for
  ``identity_stable_frames`` frames;
* a jump that lands where the *other* hand just was is a label swap: both hands
  become uncertain, histories are reset, no interaction;
* when the two hands are closer than ``min_separation_for_identity`` their
  labels cannot be trusted (crossing hands), so both are paused.

A frame is only allowed to produce motion for collision detection when it is
*continuous* with the previous sample of the same physical hand — that is what
stops a lost/recovered hand from drawing a false segment across the frame.

Pinch measurement lives in :mod:`src.gesture`: this module only decides *when*
a measurement is trustworthy (``valid``) and keeps the recovery contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Sequence

import numpy as np

from .collision import distance
from .config import AppConfig
from .gesture import (
    INDEX_TIP,
    THUMB_TIP,
    PinchDetector,
    PinchFeatures,
    PinchMeasurement,
    PinchPhase,
    extract_features,
)

SLOTS = ("L", "R")
LABEL_OF = {"L": "Left", "R": "Right"}
OTHER = {"L": "R", "R": "L"}


class HandState(str, Enum):
    FREE = "FREE"
    PINCHED = "PINCHED"
    EDITING = "EDITING"
    LOST = "LOST"


@dataclass
class HandInput:
    """Everything the interaction engine needs to know about one hand."""

    hand_id: str
    label: str
    observed: bool
    valid: bool  # confident, identity-stable, unambiguous
    lost: bool
    recovered: bool
    pinch_active: bool  # confirmed PINCHED state
    pinch_event: str | None  # "pinch" | "release" | "recovered_open" | None
    pinch_ratio: float | None  # filtered, display only
    pinch_center: np.ndarray | None
    index_tip: np.ndarray | None
    prev_index_tip: np.ndarray | None
    velocity: np.ndarray
    dt: float
    state: HandState
    samples_since_transition: int
    landmarks: np.ndarray | None
    pinch_confident: bool = False  # raw geometry supports a pinch right now
    measurement_valid: bool = False
    invalid_reason: str = "ok"
    pinch_phase: str = PinchPhase.OPEN.value
    pinch_raw: float | None = None
    closing_velocity: float | None = None
    ratio_2d: float | None = None
    ratio_3d: float | None = None
    palm_scale: float | None = None
    palm_scale_3d: float | None = None
    handedness_score: float = 0.0
    pair_ambiguous: bool = False
    thumb_angle_deg: float | None = None
    index_angle_deg: float | None = None
    pinch_space: str = "screen2d"
    evidence: int = 0
    evidence_window: int = 0
    pinch_strength: float | None = None  # 0..1 geometric closeness (observation only)
    pinch_strength_smoothed: float | None = None

    @property
    def gauge_state(self) -> str:
        """Explicit state for the on-screen gauge (R02 §6)."""
        if self.lost or not self.observed:
            return "LOST"
        if not self.measurement_valid:
            return "INVALID"
        if self.pinch_active and self.pinch_confident:
            return "PINCHED"
        if self.pinch_active:
            return "PINCHED?"
        if self.pinch_phase == PinchPhase.CLOSING.value:
            return "CLOSING"
        if self.pinch_phase == PinchPhase.OPENING.value:
            return "OPENING"
        return "OPEN"


@dataclass
class HandTrack:
    hand_id: str
    label: str
    detector: PinchDetector
    last_seen: float = -1e9
    lost_since: float | None = None
    lost_count: int = 0
    ever_seen: bool = False
    landmarks: np.ndarray | None = None
    center: np.ndarray | None = None
    pointer: np.ndarray | None = None
    prev_pointer: np.ndarray | None = None
    pinch_center: np.ndarray | None = None
    features: PinchFeatures | None = None
    measurement: PinchMeasurement | None = None
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    continuity: bool = False
    state: HandState = HandState.FREE
    unstable_frames: int = 0
    ambiguous: bool = False
    samples_since_transition: int = 0
    recovered: bool = False
    reopen_pending: bool = False
    handedness_score: float = 0.0

    def reset_motion(self, reason: str = "motion") -> None:
        self.prev_pointer = None
        self.velocity = np.zeros(2, dtype=float)
        self.continuity = False
        self.samples_since_transition = 0
        # Evidence gathered before a discontinuity says nothing about now.
        self.detector.reset(reason)


class HandMotionTracker:
    def __init__(self, cfg: AppConfig, log: Callable[..., None] | None = None):
        self.cfg = cfg
        self.log = log or (lambda *a, **k: None)
        self.tracks = {
            slot: HandTrack(
                hand_id=slot,
                label=LABEL_OF[slot],
                detector=PinchDetector(cfg.gesture, hand_id=slot),
            )
            for slot in SLOTS
        }
        self.lost_events = 0
        self.recovered_events = 0
        self.identity_events = 0
        self.frames = 0

    # ------------------------------------------------------------------ util
    def reset_all_motion(self) -> None:
        for track in self.tracks.values():
            track.reset_motion("reset_all")

    @property
    def pointer_index(self) -> int:
        return int(self.cfg.gesture.pointer_landmark)

    def _pick_observations(self, observations: Sequence) -> dict:
        best: dict = {}
        for obs in observations:
            key = obs.label[:1].upper() if obs.label else "?"
            if key not in ("L", "R"):
                continue
            if key not in best or obs.score > best[key].score:
                best[key] = obs
        return best

    def _world_landmarks(self, obs, aspect: float) -> np.ndarray:
        pts = np.array(obs.landmarks_norm, dtype=float, copy=True)
        pts[:, 1] *= aspect
        return pts

    # ---------------------------------------------------------------- update
    def update(
        self,
        observations: Iterable,
        ts: float,
        dt: float,
        aspect: float,
        editing_hands: set[str] | None = None,
    ) -> list[HandInput]:
        editing_hands = editing_hands or set()
        self.frames += 1
        picked = self._pick_observations(list(observations))

        # --- proximity-based handedness ambiguity (crossing hands) ----------
        ambiguous_ids: set[str] = set()
        if "L" in picked and "R" in picked:
            pl = self._world_landmarks(picked["L"], aspect)[INDEX_TIP]
            pr = self._world_landmarks(picked["R"], aspect)[INDEX_TIP]
            if distance(pl, pr) < self.cfg.gesture.min_separation_for_identity:
                ambiguous_ids = {"L", "R"}

        inputs: list[HandInput] = []
        for slot in SLOTS:
            track = self.tracks[slot]
            obs = picked.get(slot)
            track.ambiguous = slot in ambiguous_ids

            if obs is None:
                if track.lost_since is None:
                    track.lost_since = ts
                    if track.ever_seen:
                        track.lost_count += 1
                        self.lost_events += 1
                        self.log("tracking/lost", hand=slot, ts=ts)
                track.reset_motion("lost")
                track.state = HandState.LOST
                measurement = track.measurement
                inputs.append(
                    HandInput(
                        hand_id=slot,
                        label=track.label,
                        observed=False,
                        valid=False,
                        lost=True,
                        recovered=False,
                        pinch_active=track.detector.confirmed,
                        pinch_event=None,
                        pinch_ratio=None,
                        pinch_center=track.pinch_center,
                        index_tip=track.pointer,
                        prev_index_tip=None,
                        velocity=np.zeros(2),
                        dt=0.0,
                        state=HandState.LOST,
                        samples_since_transition=0,
                        landmarks=track.landmarks,
                        pinch_confident=False,
                        measurement_valid=False,
                        invalid_reason="lost",
                        pinch_phase=PinchPhase.INVALID.value,
                        handedness_score=track.handedness_score,
                        pair_ambiguous=track.ambiguous,
                        pinch_space=self.cfg.gesture.pinch_space,
                    )
                )
                continue

            landmarks = self._world_landmarks(obs, aspect)
            center = landmarks.mean(axis=0)
            pointer = landmarks[self.pointer_index].copy()
            recovered = track.lost_since is not None
            track.handedness_score = float(obs.score)

            # --- identity continuity ---------------------------------------
            swap = False
            jump = False
            if track.pointer is not None and not recovered:
                moved = distance(pointer, track.pointer)
                other = self.tracks[OTHER[slot]]
                other_recent = (ts - other.last_seen) < self.cfg.gesture.grace_s
                if moved > self.cfg.gesture.max_jump:
                    jump = True
                    if (
                        other_recent
                        and other.pointer is not None
                        and distance(pointer, other.pointer) < self.cfg.gesture.max_jump
                    ):
                        swap = True

            first_ever = not track.ever_seen
            if recovered:
                if first_ever:
                    self.log("tracking/first", hand=slot, ts=ts, score=round(obs.score, 3))
                else:
                    self.recovered_events += 1
                    self.log("tracking/recovered", hand=slot, ts=ts)
                track.unstable_frames = int(self.cfg.gesture.identity_stable_frames)
                track.reset_motion("recovered")
                # We cannot know whether a release happened during the gap: the
                # next stable observation decides, and an open hand must not be
                # forged into a release event.
                track.reopen_pending = (not first_ever) and track.detector.confirmed
            elif jump or swap:
                self.identity_events += 1
                track.unstable_frames = int(self.cfg.gesture.identity_stable_frames)
                track.reset_motion("identity")
                if swap:
                    self.tracks[OTHER[slot]].unstable_frames = int(
                        self.cfg.gesture.identity_stable_frames
                    )
                    self.tracks[OTHER[slot]].reset_motion("identity_swap")
                self.log("identity/uncertain", hand=slot, ts=ts, swap=swap, jump=jump)

            if track.unstable_frames > 0:
                track.unstable_frames -= 1

            stable = track.unstable_frames == 0 and not track.ambiguous
            continuity = (
                stable and not recovered and not (jump or swap) and track.prev_pointer is not None
            )

            # --- geometry ---------------------------------------------------
            track.landmarks = landmarks
            track.center = center
            track.pointer = pointer
            track.last_seen = ts
            track.lost_since = None
            track.ever_seen = True
            track.continuity = continuity

            # --- pinch measurement -----------------------------------------
            event = None
            features = None
            measurement = track.measurement
            if stable:
                features = extract_features(
                    self.cfg.gesture, ts, landmarks, getattr(obs, "world_landmarks", None),
                    previous=track.features,
                )
                measurement = track.detector.update(features)
                track.features = features
                track.measurement = measurement
                event = measurement.event
                if track.reopen_pending and measurement.valid:
                    track.reopen_pending = False
                    if (
                        measurement.confirmed
                        and measurement.raw is not None
                        and measurement.raw > self.cfg.gesture.pinch_exit
                    ):
                        # Came back already open: drop the state silently instead
                        # of emitting a release we never observed.
                        track.detector.force_release(ts)
                        measurement = track.measurement = self._invalid_copy(measurement, "recovered_open")
                        event = "recovered_open"
                    elif not measurement.confirmed:
                        event = "recovered_open"
            else:
                # Paused: no samples are added to the evidence window at all.
                measurement = self._invalid_copy(
                    measurement, "ambiguous" if track.ambiguous else "identity_uncertain"
                )

            if measurement is not None and measurement.confirmed:
                thumb = landmarks[THUMB_TIP]
                index = landmarks[INDEX_TIP]
                track.pinch_center = 0.5 * (thumb + index)

            # --- velocity ---------------------------------------------------
            prev_for_segment = (
                track.prev_pointer.copy() if (continuity and track.prev_pointer is not None) else None
            )
            if prev_for_segment is not None and 0.0 < dt <= self.cfg.interaction.max_frame_dt:
                track.velocity = (pointer - prev_for_segment) / dt
                track.samples_since_transition += 1
            else:
                track.velocity = np.zeros(2, dtype=float)
                track.samples_since_transition = 0
                prev_for_segment = None
            track.prev_pointer = pointer

            if slot in editing_hands:
                track.state = HandState.EDITING
            elif track.detector.confirmed:
                track.state = HandState.PINCHED
            else:
                track.state = HandState.FREE

            inputs.append(
                self._make_input(
                    slot=slot,
                    track=track,
                    observed=True,
                    valid=stable and continuity,
                    lost=False,
                    recovered=recovered,
                    event=event,
                    measurement=measurement,
                    features=features,
                    pointer=pointer,
                    prev_tip=prev_for_segment,
                    dt=dt,
                    landmarks=landmarks,
                )
            )
        return inputs

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _invalid_copy(measurement: PinchMeasurement | None, reason: str) -> PinchMeasurement:
        if measurement is None:
            return PinchMeasurement(
                phase=PinchPhase.INVALID,
                confirmed=False,
                event=None,
                ratio=None,
                raw=None,
                strength=None,
                strength_smoothed=None,
                evidence=0,
                window=0,
                evidence_age_s=0.0,
                valid=False,
                reason=reason,
                confidence_ok=False,
                stale_s=0.0,
            )
        return PinchMeasurement(
            phase=PinchPhase.INVALID,
            confirmed=measurement.confirmed,
            event=None,
            ratio=None,  # never show a stale number as live
            raw=measurement.raw,
            strength=None,
            strength_smoothed=None,
            evidence=measurement.evidence,
            window=measurement.window,
            evidence_age_s=measurement.evidence_age_s,
            valid=False,
            reason=reason,
            confidence_ok=False,
            stale_s=measurement.stale_s,
        )

    def _make_input(
        self,
        *,
        slot: str,
        track: HandTrack,
        observed: bool,
        valid: bool,
        lost: bool,
        recovered: bool,
        event: str | None,
        measurement: PinchMeasurement | None,
        features: PinchFeatures | None,
        pointer: np.ndarray,
        prev_tip: np.ndarray | None,
        dt: float,
        landmarks: np.ndarray,
    ) -> HandInput:
        confirmed = bool(measurement.confirmed) if measurement is not None else False
        return HandInput(
            hand_id=slot,
            label=track.label,
            observed=observed,
            valid=valid,
            lost=lost,
            recovered=recovered,
            pinch_active=confirmed,
            pinch_event=event,
            pinch_ratio=None if measurement is None else measurement.ratio,
            pinch_strength=None if measurement is None else measurement.strength,
            pinch_strength_smoothed=None if measurement is None else measurement.strength_smoothed,
            pinch_center=None if track.pinch_center is None else track.pinch_center.copy(),
            index_tip=pointer.copy(),
            prev_index_tip=None if prev_tip is None else prev_tip.copy(),
            velocity=track.velocity.copy(),
            dt=dt,
            state=track.state,
            samples_since_transition=track.samples_since_transition,
            landmarks=landmarks,
            pinch_confident=bool(measurement.confidence_ok) if measurement is not None else False,
            measurement_valid=bool(measurement.valid) if measurement is not None else False,
            invalid_reason="ok" if measurement is None else measurement.reason,
            pinch_phase=PinchPhase.OPEN.value if measurement is None else measurement.phase.value,
            pinch_raw=None if measurement is None else measurement.raw,
            closing_velocity=None if features is None else features.closing_velocity,
            ratio_2d=None if features is None else features.ratio_2d,
            ratio_3d=None if features is None else features.ratio_3d,
            palm_scale=None if features is None else features.palm_2d,
            palm_scale_3d=None if features is None else features.palm_3d,
            handedness_score=track.handedness_score,
            pair_ambiguous=track.ambiguous,
            thumb_angle_deg=None if features is None else features.thumb_angle_deg,
            index_angle_deg=None if features is None else features.index_angle_deg,
            pinch_space=self.cfg.gesture.pinch_space,
            evidence=0 if measurement is None else measurement.evidence,
            evidence_window=0 if measurement is None else measurement.window,
        )
