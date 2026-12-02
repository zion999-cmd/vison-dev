"""String interaction engine: create / edit / pluck arbitration.

This is the only place that decides *what an interaction means*. It owns:

* the strings (fixed 2-D screen segments in world units, not spatial anchors),
* endpoint occupancy (one endpoint, one hand, never two),
* the two-hand creation transaction (a separate transaction, not a global
  mutex — the free hand keeps plucking other strings while one hand edits),
* the pluck crossing test with per (hand, string) debounce and re-arming.

Rules encoded here, in the order they are evaluated (capture beats creation,
and creation never starts in the same frame as an edit):

1. a pinch *event* near a free endpoint captures it (edit);
2. otherwise, if both hands are freshly pinched and unoccupied, a creation
   transaction starts;
3. an active release commits (create) or ends (edit) — but a hand that dropped
   out of tracking for longer than the grace period cancels / releases instead,
   keeping its last valid geometry and never forging a release event;
4. free hands pluck by genuinely crossing a *static* string segment.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .collision import distance, map_range, normal_speed, point_segment_distance, segment_intersection
from .config import AppConfig
from .hand_motion import HandInput
from .palette import ColorPalette
from .vibration import StringVibration, amplitude_px_for_force, excite

HAND_RANK = {"L": 0, "R": 1}


@dataclass
class VString:
    id: int
    p0: np.ndarray
    p1: np.ndarray
    color: tuple[int, int, int]
    created_ts: float
    vibration: StringVibration | None = None
    plucks: int = 0

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))

    def frequency(self, cfg: AppConfig) -> float:
        length = max(self.length, 1e-6)
        return float(np.clip(cfg.strings.freq_k / length, cfg.strings.freq_min, cfg.strings.freq_max))


@dataclass
class PendingCreate:
    p0: np.ndarray
    p1: np.ndarray
    color: tuple[int, int, int]
    hands: tuple[str, str]
    start_ts: float


@dataclass
class PluckEvent:
    ts: float
    string_id: int
    hand_id: str
    point: np.ndarray
    u: float
    freq: float
    length: float
    speed: float
    force: float


@dataclass
class StringEvent:
    kind: str  # create/start | create/commit | create/cancel | edit/start | edit/commit | edit/end
    ts: float
    string_id: int | None = None
    hands: tuple[str, ...] = ()
    detail: dict = field(default_factory=dict)


@dataclass
class FrameResult:
    events: list[StringEvent] = field(default_factory=list)
    plucks: list[PluckEvent] = field(default_factory=list)
    editing_hands: set[str] = field(default_factory=set)
    interaction_state: str = "IDLE"


class StringEngine:
    def __init__(self, cfg: AppConfig, log: Callable[..., None] | None = None, rng: random.Random | None = None):
        self.cfg = cfg
        self.log = log or (lambda *a, **k: None)
        self.rng = rng or random.Random()
        self.palette = ColorPalette(
            saturation=cfg.strings.color_saturation,
            value=cfg.strings.color_value,
            golden_angle=cfg.strings.golden_angle,
            seed=cfg.strings.color_seed,
        )
        self._color_index = 0
        self.strings: list[VString] = []
        self.pending: PendingCreate | None = None
        self.editing: dict[str, tuple[int, int]] = {}  # hand_id -> (string_id, end)
        self.occ: dict[tuple[int, int], str] = {}  # (string_id, end) -> hand_id
        self._armed: dict[str, bool] = {"L": True, "R": True}
        # A pinch event can arrive on a frame whose geometry is momentarily
        # unusable (raw confidence fails, identity unstable, ...). Dropping it
        # loses the gesture, so it is kept as a *bounded* pending intent that can
        # be consumed exactly once on the next usable frame.
        self._pending_since: dict[str, float] = {}
        self._lost_since: dict[str, float] = {}
        self._pluck_state: dict[tuple[str, int], dict] = {}
        self._next_id = 1
        self.pluck_count = 0
        self.create_count = 0
        self.cancel_count = 0

    # ------------------------------------------------------------------ API
    @property
    def active_edits(self) -> set[str]:
        return set(self.editing.keys())

    def editing_string_ids(self) -> set[int]:
        return {sid for sid, _ in self.editing.values()}

    def stored_endpoints(self) -> list[tuple[int, int, np.ndarray]]:
        out = []
        for s in self.strings:
            out.append((s.id, 0, s.p0))
            out.append((s.id, 1, s.p1))
        return out

    def _is_free(self, sid: int, end: int) -> bool:
        return (sid, end) not in self.occ

    def _pick_color(self) -> tuple[int, int, int]:
        """Next color from the explicit palette or the golden-angle generator."""
        palette = list(self.cfg.strings.palette)
        if palette:
            color = palette[self._color_index % len(palette)]
            self._color_index += 1
            return tuple(int(c) for c in color)
        return self.palette.next_color()

    def remap_aspect(self, old_aspect: float, new_aspect: float) -> None:
        """Keep the same on-screen *relative* position when the window resizes."""
        if abs(old_aspect - new_aspect) < 1e-9:
            return
        k = new_aspect / old_aspect
        for s in self.strings:
            s.p0 = np.array([s.p0[0], s.p0[1] * k])
            s.p1 = np.array([s.p1[0], s.p1[1] * k])
        if self.pending is not None:
            self.pending.p0 = np.array([self.pending.p0[0], self.pending.p0[1] * k])
            self.pending.p1 = np.array([self.pending.p1[0], self.pending.p1[1] * k])

    # -------------------------------------------------------------- actions
    def clear_all(self, ts: float) -> list[StringEvent]:
        events: list[StringEvent] = []
        for hand in list(self.editing.keys()):
            events.append(StringEvent("edit/end", ts, self.editing[hand][0], (hand,), {"reason": "clear"}))
        self.editing.clear()
        self.occ.clear()
        self._pluck_state.clear()
        if self.pending is not None:
            events.append(StringEvent("create/cancel", ts, None, self.pending.hands, {"reason": "clear"}))
            self.pending = None
        count = len(self.strings)
        self.strings.clear()
        self._armed = {"L": True, "R": True}
        self._pending_since.clear()
        events.append(StringEvent("strings/clear", ts, None, (), {"removed": count}))
        return events

    def undo_last(self, ts: float) -> list[StringEvent]:
        events: list[StringEvent] = []
        if not self.strings:
            return events
        target = max(self.strings, key=lambda s: (s.created_ts, s.id))
        for hand, (sid, _end) in list(self.editing.items()):
            if sid == target.id:
                self.editing.pop(hand, None)
                events.append(StringEvent("edit/end", ts, sid, (hand,), {"reason": "undo"}))
        self.strings = [s for s in self.strings if s.id != target.id]
        for key in [k for k in self.occ if k[0] == target.id]:
            self.occ.pop(key, None)
        for key in [k for k in self._pluck_state if k[1] == target.id]:
            self._pluck_state.pop(key, None)
        events.append(StringEvent("string/undo", ts, target.id, ()))
        return events

    # --------------------------------------------------------------- update
    def update(self, hands: Iterable[HandInput], ts: float, dt: float) -> FrameResult:
        result = FrameResult()
        hmap = {h.hand_id: h for h in hands}
        events = result.events

        # -- pinch arming + bounded pending intent -------------------------
        timeout = float(self.cfg.gesture.pending_timeout_s)
        for h in hands:
            if h.pinch_event == "pinch":
                self._armed[h.hand_id] = True
                self._pending_since[h.hand_id] = ts
            elif h.pinch_event in ("release", "recovered_open"):
                self._armed[h.hand_id] = False
                self._pending_since.pop(h.hand_id, None)
        for hand_id, since in list(self._pending_since.items()):
            h = hmap.get(hand_id)
            # cancel on loss, identity ambiguity, or expiry (bounded intent)
            if h is None or h.lost or h.pair_ambiguous or not h.measurement_valid:
                if h is not None and h.lost and lost_for.get(hand_id, 0.0) <= self.cfg.gesture.grace_s:
                    continue  # brief loss: keep the intent until the grace expires
                self._pending_since.pop(hand_id, None)
                self._armed[hand_id] = False
                continue
            if ts - since > timeout:
                self._pending_since.pop(hand_id, None)
                self._armed[hand_id] = False

        # -- lost bookkeeping ----------------------------------------------
        lost_for: dict[str, float] = {}
        for h in hands:
            if h.lost:
                self._lost_since.setdefault(h.hand_id, ts)
                lost_for[h.hand_id] = ts - self._lost_since[h.hand_id]
            else:
                self._lost_since.pop(h.hand_id, None)
                lost_for[h.hand_id] = 0.0

        grace = self.cfg.gesture.grace_s

        # -- pending create: commit / cancel -------------------------------
        if self.pending is not None:
            pending = self.pending
            reason = None
            for hid in pending.hands:
                h = hmap.get(hid)
                if h is None:
                    continue
                # Precedence: a hand we have lost cannot produce an observed
                # release on the same frame; the grace timer decides instead.
                if h.lost and lost_for.get(hid, 0.0) > grace:
                    reason = "lost"
                elif h.lost and h.pinch_event is None:
                    reason = None
                elif h.pinch_event == "recovered_open":
                    reason = "recovered_open"
                elif h.pinch_event == "release":
                    reason = "release"
            if reason == "release" and any(hmap.get(hid) is not None and hmap[hid].lost for hid in pending.hands):
                # Simultaneous release + loss: loss wins. We cannot vouch for the
                # geometry that was measured while one hand was not tracked.
                reason = "lost"
            if reason == "release":
                length = float(np.linalg.norm(pending.p1 - pending.p0))
                if length < self.cfg.interaction.min_string_len:
                    self.pending = None
                    self.cancel_count += 1
                    events.append(
                        StringEvent("create/cancel", ts, None, pending.hands, {"reason": "too_short", "length": round(length, 4)})
                    )
                else:
                    string = VString(
                        id=self._next_id,
                        p0=pending.p0.copy(),
                        p1=pending.p1.copy(),
                        color=pending.color,
                        created_ts=ts,
                    )
                    self._next_id += 1
                    self.strings.append(string)
                    self.create_count += 1
                    self.pending = None
                    events.append(
                        StringEvent(
                            "create/commit",
                            ts,
                            string.id,
                            pending.hands,
                            {"length": round(length, 4), "freq": round(string.frequency(self.cfg), 1)},
                        )
                    )
            elif reason is not None:
                self.pending = None
                self.cancel_count += 1
                events.append(StringEvent("create/cancel", ts, None, pending.hands, {"reason": reason}))
            else:
                # keep the last valid pinch positions; only advance on valid frames
                pl = hmap.get(pending.hands[0])
                pr = hmap.get(pending.hands[1])
                if (
                    pl is not None
                    and pr is not None
                    and pl.valid
                    and pr.valid
                    and pl.pinch_confident
                    and pr.pinch_confident
                    and pl.pinch_center is not None
                    and pr.pinch_center is not None
                ):
                    pending.p0 = pl.pinch_center.copy()
                    pending.p1 = pr.pinch_center.copy()

        # -- active edits: drag / end --------------------------------------
        for hand_id, (sid, end) in list(self.editing.items()):
            h = hmap.get(hand_id)
            string = self._find(sid)
            if h is None or string is None:
                self._end_edit(hand_id, ts, "gone", events)
                continue
            if lost_for.get(hand_id, 0.0) > grace:
                self._end_edit(hand_id, ts, "lost", events)
                continue
            if h.pinch_event == "recovered_open":
                self._end_edit(hand_id, ts, "recovered_open", events)
                continue
            if h.pinch_event == "release":
                self._end_edit(hand_id, ts, "release", events)
                continue
            if h.valid and h.measurement_valid and h.pinch_confident and h.pinch_center is not None:
                cand = h.pinch_center.copy()
                other = string.p1 if end == 0 else string.p0
                if distance(cand, other) >= self.cfg.interaction.min_string_len:
                    if end == 0:
                        string.p0 = cand
                    else:
                        string.p1 = cand
                # else: keep the last valid position

        # -- pinch intents: capture endpoint, else start creation -----------
        fresh = [
            h
            for h in hands
            if h.valid
            and h.measurement_valid
            and h.pinch_confident
            and self._armed.get(h.hand_id, False)
            and h.hand_id in self._pending_since
            and h.hand_id not in self.editing
            and not h.pair_ambiguous
        ]
        if fresh:
            fresh.sort(
                key=lambda h: (
                    self._nearest_free_endpoint(h.pinch_center)[0],
                    HAND_RANK.get(h.hand_id, 9),
                )
            )
            for h in fresh:
                if self.editing:  # only one edit at a time by design
                    break
                if h.pinch_center is None:
                    continue
                dist, sid, end = self._nearest_free_endpoint(h.pinch_center)
                if sid is not None and dist <= self.cfg.interaction.capture_radius:
                    self.editing[h.hand_id] = (sid, end)
                    self.occ[(sid, end)] = h.hand_id
                    self._armed[h.hand_id] = False
                    self._pending_since.pop(h.hand_id, None)
                    events.append(
                        StringEvent("edit/start", ts, sid, (h.hand_id,), {"end": end, "dist": round(dist, 4)})
                    )

            if self.pending is None and not self.editing:
                left, right = hmap.get("L"), hmap.get("R")
                if self._can_create(left, right, fresh):
                    color = self._pick_color()
                    self.pending = PendingCreate(
                        p0=left.pinch_center.copy(),
                        p1=right.pinch_center.copy(),
                        color=color,
                        hands=("L", "R"),
                        start_ts=ts,
                    )
                    self._armed["L"] = False
                    self._armed["R"] = False
                    self._pending_since.pop("L", None)
                    self._pending_since.pop("R", None)
                    events.append(StringEvent("create/start", ts, None, ("L", "R"), {"color": list(color)}))

        # -- pluck ---------------------------------------------------------
        result.plucks = self._detect_plucks(hands, hmap, ts, dt)

        # -- housekeeping ---------------------------------------------------
        self._rearm_plucks(hands, ts)

        result.editing_hands = set(self.editing.keys())
        result.interaction_state = self._state(hmap)
        return result

    # -------------------------------------------------------------- helpers
    def _can_create(self, left: HandInput | None, right: HandInput | None, fresh: list[HandInput]) -> bool:
        if left is None or right is None:
            return False
        if len(self.strings) + (1 if self.pending else 0) >= self.cfg.interaction.max_strings:
            return False
        if not fresh:
            return False
        fresh_ids = {h.hand_id for h in fresh}
        for h in (left, right):
            if not h.valid or not h.measurement_valid or not h.pinch_confident or h.pinch_center is None:
                return False
            if h.hand_id in self.editing:
                return False
            if not self._armed.get(h.hand_id, False):
                return False
        # at least one side must have just pinched: no spontaneous creation
        return bool(fresh_ids & {"L", "R"})

    def _nearest_free_endpoint(self, point: np.ndarray | None) -> tuple[float, int | None, int]:
        if point is None:
            return float("inf"), None, 0
        best = (float("inf"), None, 0)
        for sid, end, p in self.stored_endpoints():
            if not self._is_free(sid, end):
                continue
            d = distance(point, p)
            if d < best[0]:
                best = (d, sid, end)
        return best

    def _find(self, sid: int) -> VString | None:
        for s in self.strings:
            if s.id == sid:
                return s
        return None

    def _end_edit(self, hand_id: str, ts: float, reason: str, events: list[StringEvent]) -> None:
        entry = self.editing.pop(hand_id, None)
        if entry is None:
            return
        sid, _end = entry
        self.occ.pop((sid, _end), None)
        kind = "edit/commit" if reason == "release" else "edit/end"
        events.append(StringEvent(kind, ts, sid, (hand_id,), {"reason": reason}))

    def _detect_plucks(self, hands: Iterable[HandInput], hmap: dict[str, HandInput], ts: float, dt: float) -> list[PluckEvent]:
        plucks: list[PluckEvent] = []
        if not self.strings:
            return plucks
        busy = self.editing_string_ids()
        creating = set(self.pending.hands) if self.pending is not None else set()

        for h in hands:
            if not h.valid or h.lost or h.pinch_active:
                continue
            if h.hand_id in self.editing or h.hand_id in creating:
                continue
            if h.prev_index_tip is None or h.index_tip is None:
                continue
            if not (0.0 < dt <= self.cfg.interaction.max_frame_dt):
                continue
            if h.samples_since_transition < 1:
                continue

            crossings = []
            for s in self.strings:
                if s.id in busy:
                    continue  # the string being edited must not fire on its own motion
                hit = segment_intersection(h.prev_index_tip, h.index_tip, s.p0, s.p1)
                if hit is None:
                    continue
                t, u = hit
                state = self._pluck_state.get((h.hand_id, s.id))
                if state is not None and not state["armed"]:
                    continue
                speed = normal_speed(h.velocity, s.p0, s.p1)
                crossings.append((t, s, u, speed))
            crossings.sort(key=lambda item: item[0])
            for t, s, u, speed in crossings:
                if speed < self.cfg.interaction.pluck_min_normal_speed:
                    continue  # near-static / parallel motion is not a pluck
                force = map_range(speed, self.cfg.interaction.pluck_speed_floor, self.cfg.interaction.pluck_speed_ceil)
                freq = s.frequency(self.cfg)
                point = h.prev_index_tip + t * (h.index_tip - h.prev_index_tip)
                amp_world = amplitude_px_for_force(force, self.cfg.vibration) / self.cfg.vibration.reference_width_px
                s.vibration = excite(
                    self.cfg.vibration, s.vibration, freq, amp_world, ts, s.length
                )
                s.plucks += 1
                self.pluck_count += 1
                self._pluck_state[(h.hand_id, s.id)] = {"armed": False, "t": ts}
                plucks.append(
                    PluckEvent(
                        ts=ts,
                        string_id=s.id,
                        hand_id=h.hand_id,
                        point=point,
                        u=u,
                        freq=freq,
                        length=s.length,
                        speed=speed,
                        force=force,
                    )
                )
        return plucks

    def _rearm_plucks(self, hands: Iterable[HandInput], ts: float) -> None:
        alive_strings = {s.id for s in self.strings}
        alive_hands = {h.hand_id for h in hands}
        for key in [k for k in self._pluck_state if k[0] not in alive_hands or k[1] not in alive_strings]:
            self._pluck_state.pop(key, None)

        hmap = {h.hand_id: h for h in hands}
        for (hand_id, sid), state in list(self._pluck_state.items()):
            if state["armed"]:
                continue
            if ts - state["t"] < self.cfg.interaction.rearm_time_s:
                continue
            h = hmap.get(hand_id)
            string = self._find(sid)
            if h is None or string is None or h.index_tip is None:
                continue
            dist, _ = point_segment_distance(h.index_tip, string.p0, string.p1)
            if dist > self.cfg.interaction.rearm_distance:
                state["armed"] = True

    def _state(self, hmap: dict[str, HandInput]) -> str:
        if self.pending is not None:
            return "CREATING"
        if self.editing:
            return "EDITING"
        return "IDLE"
