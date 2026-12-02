"""Hand identity, continuity and per-hand motion history.

Identity is *never* taken from an array index. Each of the two slots is keyed by
the handedness label and validated by positional continuity every frame:

* a large position jump for the same label is an identity discontinuity, not a
  fast hand — history is dropped and the hand is paused for
  ``identity_stable_frames`` frames;
* a jump that lands where the *other* hand just was is a label swap, and is
  treated as: both hands uncertain, histories reset, no interaction;
* when the two hands are closer than ``min_separation_for_identity`` their
  labels cannot be trusted (crossing hands), so both are paused.

A tracked frame is only allowed to produce motion for collision detection when
it is *continuous* with the previous sample of the same physical hand. That is
what stops a lost/recovered hand from drawing a false segment across the frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Sequence

import numpy as np

from .collision import distance
from .config import AppConfig
from .gesture import PinchTracker, palm_scale
from .hand_tracker import INDEX_TIP, MIDDLE_MCP, THUMB_TIP, WRIST, HandObservation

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
    pinch_active: bool
    pinch_event: str | None  # "pinch" | "release" | "recovered_open" | None
    pinch_ratio: float
    pinch_center: np.ndarray | None
    index_tip: np.ndarray | None
    prev_index_tip: np.ndarray | None
    velocity: np.ndarray
    dt: float
    state: HandState
    samples_since_transition: int
    landmarks: np.ndarray | None
    pinch_confident: bool = False  # still genuinely pinched, not on the way out


@dataclass
class HandTrack:
    hand_id: str
    label: str
    pinch: PinchTracker
    last_seen: float = -1e9
    lost_since: float | None = None
    lost_count: int = 0
    ever_seen: bool = False
    landmarks: np.ndarray | None = None
    center: np.ndarray | None = None
    index_tip: np.ndarray | None = None
    prev_index_tip: np.ndarray | None = None
    pinch_center: np.ndarray | None = None
    pinch_ratio: float = 1.0
    palm_scale: float = 0.0
    palm_scale_3d: float = 0.0
    pinch_ratio_3d: float = 1.0
    pinch_active: bool = False
    pinch_event: str | None = None
    pinch_confident: bool = False
    reopen_pending: bool = False
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    continuity: bool = False
    state: HandState = HandState.FREE
    unstable_frames: int = 0
    ambiguous: bool = False
    samples_since_transition: int = 0
    recovered: bool = False

    def reset_motion(self) -> None:
        self.prev_index_tip = None
        self.velocity = np.zeros(2, dtype=float)
        self.continuity = False
        self.samples_since_transition = 0
        # The median window describes a previous, possibly different pose; a
        # stale window would delay (or fake) the next release decision.
        self.pinch.reset_history()


class HandMotionTracker:
    def __init__(self, cfg: AppConfig, log: Callable[..., None] | None = None):
        self.cfg = cfg
        self.log = log or (lambda *a, **k: None)
        self.tracks = {
            slot: HandTrack(
                hand_id=slot,
                label=LABEL_OF[slot],
                pinch=PinchTracker(cfg.gesture),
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
            track.reset_motion()

    def _pick_observations(self, observations: Sequence[HandObservation]) -> dict[str, HandObservation]:
        best: dict[str, HandObservation] = {}
        for obs in observations:
            key = obs.label[:1].upper() if obs.label else "?"
            if key not in ("L", "R"):
                continue
            if key not in best or obs.score > best[key].score:
                best[key] = obs
        return best

    def _world_landmarks(self, obs: HandObservation, aspect: float) -> np.ndarray:
        pts = np.array(obs.landmarks_norm, dtype=float, copy=True)
        pts[:, 1] *= aspect
        return pts

    def _pinch_inputs(self, landmarks: np.ndarray, obs, track: HandTrack):
        """Thumb tip, index tip and palm scale in the configured measurement space."""
        w = obs.world_landmarks
        if w is not None:
            w = np.asarray(w, dtype=float)
            if track.palm_scale_3d > 1e-6:
                track.pinch_ratio_3d = float(
                    np.linalg.norm(w[THUMB_TIP] - w[INDEX_TIP]) / track.palm_scale_3d
                )
        if self.cfg.gesture.pinch_space == "world3d" and w is not None and track.palm_scale_3d > 1e-6:
            return w[THUMB_TIP], w[INDEX_TIP], track.palm_scale_3d
        return landmarks[THUMB_TIP], landmarks[INDEX_TIP], track.palm_scale

    # ---------------------------------------------------------------- update
    def update(
        self,
        observations: Iterable[HandObservation],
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
            track.pinch_event = None
            track.ambiguous = slot in ambiguous_ids

            if obs is None:
                if track.lost_since is None:
                    track.lost_since = ts
                    if track.ever_seen:
                        # "lost" means a tracked hand disappeared; a hand that was
                        # never there is not a loss event.
                        track.lost_count += 1
                        self.lost_events += 1
                        self.log("tracking/lost", hand=slot, ts=ts)
                track.reset_motion()
                track.state = HandState.LOST
                inputs.append(
                    HandInput(
                        hand_id=slot,
                        label=track.label,
                        observed=False,
                        valid=False,
                        lost=True,
                        recovered=False,
                        pinch_active=track.pinch_active,
                        pinch_event=None,
                        pinch_ratio=track.pinch_ratio,
                        pinch_center=track.pinch_center,
                        index_tip=track.index_tip,
                        prev_index_tip=None,
                        velocity=np.zeros(2),
                        dt=0.0,
                        state=HandState.LOST,
                        samples_since_transition=0,
                        landmarks=track.landmarks,
                        pinch_confident=False,
                    )
                )
                continue

            landmarks = self._world_landmarks(obs, aspect)
            center = landmarks.mean(axis=0)
            index_tip = landmarks[INDEX_TIP].copy()
            recovered = track.lost_since is not None

            # --- identity continuity ---------------------------------------
            swap = False
            jump = False
            if track.index_tip is not None and not recovered:
                moved = distance(index_tip, track.index_tip)
                other = self.tracks[OTHER[slot]]
                other_recent = (ts - other.last_seen) < self.cfg.gesture.grace_s
                if moved > self.cfg.gesture.max_jump:
                    jump = True
                    if (
                        other_recent
                        and other.index_tip is not None
                        and distance(index_tip, other.index_tip) < self.cfg.gesture.max_jump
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
                track.reset_motion()
                # If the hand was pinching when tracking dropped, we cannot know
                # whether a release happened during the gap: the next stable
                # observation decides, and an open hand must not be forged into
                # a "release" event.
                track.reopen_pending = (not first_ever) and track.pinch.active
            elif jump or swap:
                self.identity_events += 1
                track.unstable_frames = int(self.cfg.gesture.identity_stable_frames)
                track.reset_motion()
                if swap:
                    self.tracks[OTHER[slot]].unstable_frames = int(
                        self.cfg.gesture.identity_stable_frames
                    )
                    self.tracks[OTHER[slot]].reset_motion()
                self.log("identity/uncertain", hand=slot, ts=ts, swap=swap, jump=jump)

            if track.unstable_frames > 0:
                track.unstable_frames -= 1

            stable = track.unstable_frames == 0 and not track.ambiguous
            continuity = stable and not recovered and not (jump or swap) and track.prev_index_tip is not None

            # --- geometry update -------------------------------------------
            track.landmarks = landmarks
            track.center = center
            track.index_tip = index_tip
            track.last_seen = ts
            track.lost_since = None
            track.ever_seen = True
            track.palm_scale = palm_scale(landmarks, self.cfg.gesture.palm_scale_points)
            track.palm_scale_3d = 0.0
            if obs.world_landmarks is not None:
                w = np.asarray(obs.world_landmarks, dtype=float)
                a, b = self.cfg.gesture.palm_scale_points
                track.palm_scale_3d = float(np.linalg.norm(w[int(a)] - w[int(b)]))
            track.continuity = continuity
            track.ambiguous = slot in ambiguous_ids

            # --- pinch (paused while identity is not trustworthy) ----------
            event = None
            if stable:
                thumb_pt, index_pt, scale = self._pinch_inputs(landmarks, obs, track)
                event = track.pinch.update(thumb_pt, index_pt, scale)
                track.pinch_ratio = track.pinch.ratio
                if track.reopen_pending:
                    track.reopen_pending = False
                    if track.pinch.active and track.pinch_ratio > self.cfg.gesture.pinch_exit:
                        # Came back already open. No continuous release was ever
                        # observed, so drop the pinch state silently instead of
                        # emitting a release event.
                        track.pinch.active = False
                        track.pinch._enter_count = 0
                        track.pinch._exit_count = 0
                        event = "recovered_open"
                    elif not track.pinch.active:
                        event = "recovered_open"
            else:
                track.pinch_ratio = track.pinch.ratio

            track.pinch_active = track.pinch.active
            track.pinch_event = event
            # Deliberately uses the *raw* ratio: the median lags by a few
            # frames, and dragging an endpoint with a lagging "still pinched"
            # verdict makes the end jump when the fingers open.
            track.pinch_confident = bool(
                track.pinch.active and track.pinch.raw_ratio <= self.cfg.gesture.pinch_exit
            )
            if self.cfg.gesture.pinch_space == "world3d":
                track.pinch_confident = track.pinch_confident and (
                    track.palm_scale_3d >= self.cfg.gesture.palm_scale_min_m
                )
            if track.pinch_active:
                thumb = landmarks[THUMB_TIP]
                index = landmarks[INDEX_TIP]
                track.pinch_center = 0.5 * (thumb + index)
            elif event in ("release", "recovered_open"):
                pass  # keep last pinch centre: endpoints must not jump on release

            # --- velocity ---------------------------------------------------
            prev_for_segment = track.prev_index_tip.copy() if (continuity and track.prev_index_tip is not None) else None
            if prev_for_segment is not None and 0.0 < dt <= self.cfg.interaction.max_frame_dt:
                track.velocity = (index_tip - prev_for_segment) / dt
                track.samples_since_transition += 1
            else:
                track.velocity = np.zeros(2, dtype=float)
                track.samples_since_transition = 0
                prev_for_segment = None
            track.prev_index_tip = index_tip

            if slot in editing_hands:
                track.state = HandState.EDITING
            elif track.pinch_active:
                track.state = HandState.PINCHED
            else:
                track.state = HandState.FREE

            inputs.append(
                HandInput(
                    hand_id=slot,
                    label=track.label,
                    observed=True,
                    valid=stable and continuity,
                    lost=False,
                    recovered=recovered,
                    pinch_active=track.pinch_active,
                    pinch_event=event,
                    pinch_ratio=float(track.pinch_ratio),
                    pinch_center=None if track.pinch_center is None else track.pinch_center.copy(),
                    index_tip=index_tip.copy(),
                    prev_index_tip=None if prev_for_segment is None else prev_for_segment.copy(),
                    velocity=track.velocity.copy(),
                    dt=dt,
                    state=track.state,
                    samples_since_transition=track.samples_since_transition,
                    landmarks=landmarks,
                    pinch_confident=track.pinch_confident,
                )
            )
        return inputs
