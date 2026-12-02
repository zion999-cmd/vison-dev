"""R02 §2.2: measurement validity, evidence counting, pending intent, recovery.

These are the regressions the reviewed baseline was missing:

* a confirmed pinch is a *count of raw samples*, never a smoothed threshold;
* invalid measurements never move endpoints, create strings, release, or leave a
  stale ratio on screen;
* a pinch event that fires on a frame whose geometry is momentarily unusable is
  not lost — it survives as a bounded pending intent and is consumed once.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import Rig, add_string, make_hand
from src.config import load_config
from src.gesture import PinchDetector, PinchPhase, extract_features
from src.hand_motion import HandMotionTracker
from src.hand_tracker import HandObservation
from conftest import ASPECT, landmarks_for

DT = 1.0 / 30.0


def _features(cfg, ts, ratio, palm=0.10, world=None):
    """Synthetic features with an exact ratio (2-D space)."""
    pts = np.zeros((21, 2))
    pts[0] = (0.5, 0.5)
    pts[9] = (0.5, 0.5 + palm)
    pts[8] = (0.5, 0.5 + palm * 0.8)
    pts[4] = pts[8] + np.array([ratio * palm, 0.0])
    return extract_features(cfg.gesture, ts, pts, world)


# --------------------------------------------------------------- evidence
def test_evidence_counts_decide_not_a_smoothed_threshold(cfg):
    det = PinchDetector(cfg.gesture)
    # 3 of 5 samples below the enter threshold is not enough (4 required)
    for i, ratio in enumerate([0.10, 0.50, 0.10, 0.50, 0.10, 0.10]):
        m = det.update(_features(cfg, i * DT, ratio))
        assert m.confirmed is False, f"frame {i}: {m.ratio=} {m.evidence=}"
    # ... a fourth low sample inside the window finally flips it
    m = det.update(_features(cfg, 7 * DT, 0.10))
    assert m.confirmed is True and m.event == "pinch"
    assert m.evidence == 4 and m.window == 5


def test_warmup_prevents_instant_pinch(cfg):
    det = PinchDetector(cfg.gesture)
    m = det.update(_features(cfg, 0.0, 0.05))
    assert m.confirmed is False  # warm-up: one sample is not evidence


def test_held_stationary_pinch_stays_confirmed(cfg):
    det = PinchDetector(cfg.gesture)
    for i in range(5):
        det.update(_features(cfg, i * DT, 0.10))
    assert det.confirmed is True
    # velocity is not required: a motionless pinch keeps its state forever
    for i in range(5, 40):
        m = det.update(_features(cfg, i * DT, 0.10))
        assert m.confirmed is True
        assert m.phase is PinchPhase.PINCHED


def test_invalid_samples_never_count_as_evidence(cfg):
    det = PinchDetector(cfg.gesture)
    bad = extract_features(cfg.gesture, 0.0, None, None)  # no landmarks at all
    assert bad.valid is False
    for i in range(10):
        m = det.update(bad)
        assert m.valid is False
        assert m.ratio is None  # no stale number presented as live
        assert m.confirmed is False
    # a real pinch afterwards still needs its full evidence window
    for i, ratio in enumerate([0.10, 0.10, 0.10]):
        m = det.update(_features(cfg, 1.0 + i * DT, ratio))
    assert m.confirmed is False


def test_world3d_mode_does_not_fall_back_to_2d(cfg):
    cfg.gesture.pinch_space = "world3d"
    feats = _features(cfg, 0.0, 0.05)  # screen landmarks present, no world frame
    assert feats.valid is False
    assert feats.reason == "no_world"
    assert feats.ratio_2d is not None  # still reported for the logs
    assert feats.ratio is None


def test_nonfinite_geometry_is_rejected(cfg):
    pts = np.zeros((21, 2))
    pts[8] = (np.nan, 0.5)
    feats = extract_features(cfg.gesture, 0.0, pts, None)
    assert feats.valid is False
    assert feats.reason in ("nonfinite", "no_landmarks")


def test_palm_scale_gate_pauses_the_measurement(cfg):
    feats = _features(cfg, 0.0, 0.05, palm=0.001)
    assert feats.valid is False
    assert feats.reason == "palm_too_small"


# ------------------------------------------------------- pending intent
def test_pinch_event_is_not_lost_when_geometry_blinks(cfg):
    """The reviewed bug: the event fires, raw confidence fails, gesture is dropped."""
    rig = Rig(cfg)
    add_string(rig.engine, (0.20, 0.30), (0.80, 0.30), cfg)
    blink = make_hand("L", (0.22, 0.30), pinch_active=True, pinch_event="pinch",
                      pinch_confident=False)
    first = rig.engine.update([blink], 0.5, DT)
    assert first.events == [] and rig.engine.editing == {}  # nothing acted yet
    assert rig.engine._pending_since.get("L") is not None  # ...but the intent is kept
    good = make_hand("L", (0.22, 0.30), pinch_active=True, pinch_event=None,
                     pinch_confident=True)
    second = rig.engine.update([good], 0.5 + DT, DT)
    assert [e.kind for e in second.events] == ["edit/start"]
    assert rig.engine.editing == {"L": (1, 0)}
    assert "L" not in rig.engine._pending_since  # consumed exactly once
    third = rig.engine.update([good], 0.5 + 2 * DT, DT)
    assert third.events == []  # never fires twice


def test_pending_intent_expires(cfg):
    rig = Rig(cfg)
    add_string(rig.engine, (0.20, 0.30), (0.80, 0.30), cfg)
    blink = make_hand("L", (0.22, 0.30), pinch_active=True, pinch_event="pinch",
                      pinch_confident=False)
    rig.engine.update([blink], 0.5, DT)
    assert "L" in rig.engine._pending_since
    late = make_hand("L", (0.22, 0.30), pinch_active=True, pinch_confident=True)
    res = rig.engine.update([late], 0.5 + cfg.gesture.pending_timeout_s + 0.1, DT)
    assert res.events == [] and rig.engine.editing == {}
    assert "L" not in rig.engine._pending_since


def test_invalid_measurement_never_moves_an_endpoint(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    rig.hold_hands(7, {"L": {"index": (0.30, 0.50)}})
    assert rig.engine.editing == {"L": (string.id, 0)}
    before = string.p0.copy()
    invalid = make_hand("L", (0.55, 0.55), pinch_active=True, pinch_confident=False,
                        measurement_valid=False)
    rig.engine.update([invalid], 10.0, DT)
    assert np.allclose(string.p0, before)


def test_simultaneous_release_and_loss_cancels_instead_of_committing(cfg):
    """Loss wins over a release observed on the same frame (R02 §2.2)."""
    rig = Rig(cfg)
    hands = {"L": {"index": (0.25, 0.30)}, "R": {"index": (0.75, 0.30)}}
    rig.hold_hands(7, hands)
    assert rig.engine.pending is not None
    lost = make_hand("L", (0.25, 0.30), lost=True)
    releasing = make_hand("R", (0.75, 0.30), pinch_active=True, pinch_event="release",
                          pinch_confident=False)
    res = rig.engine.update([lost, releasing], 1.0, DT)
    kinds = [e.kind for e in res.events]
    assert "create/commit" not in kinds
    assert any(e.kind == "create/cancel" and e.detail.get("reason") == "lost" for e in res.events)
    assert rig.engine.pending is None
    assert rig.engine.strings == []
