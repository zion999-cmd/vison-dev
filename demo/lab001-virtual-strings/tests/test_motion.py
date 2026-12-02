"""Tracking reliability (spec 5): pinch hysteresis, loss, recovery, identity."""

from __future__ import annotations

import numpy as np

from conftest import Rig, add_string, make_hand
from src.hand_motion import HandMotionTracker
from src.hand_tracker import HandObservation
from conftest import landmarks_for

DT = 1.0 / 30.0


def test_pinch_hysteresis(cfg):
    rig = Rig(cfg)
    # ratio between enter (0.40) and exit (0.62) must not chatter
    rig.hold_hands(5, {"L": {"index": (0.5, 0.5), "ratio": 0.5}})
    assert rig.motion.tracks["L"].pinch.active is False
    rig.hold_hands(4, {"L": {"index": (0.5, 0.5), "ratio": 0.30}})
    assert rig.motion.tracks["L"].pinch.active is True
    rig.hold_hands(4, {"L": {"index": (0.5, 0.5), "ratio": 0.50}})
    assert rig.motion.tracks["L"].pinch.active is True  # still inside hysteresis band
    rig.hold_hands(4, {"L": {"index": (0.5, 0.5), "ratio": 0.70}})
    assert rig.motion.tracks["L"].pinch.active is False


def test_pinch_judgement_pauses_on_invalid_palm_scale(cfg):
    rig = Rig(cfg)
    rig.hold_hands(4, {"L": {"index": (0.5, 0.5), "ratio": 0.2, "palm": 0.01}})
    assert rig.motion.tracks["L"].pinch.active is False  # palm too small to judge


def test_lost_hand_cancels_pending_creation(cfg):
    rig = Rig(cfg)
    hands = {"L": {"index": (0.25, 0.30)}, "R": {"index": (0.75, 0.30)}}
    rig.hold_hands(2, hands)
    assert rig.engine.pending is not None
    rig.hold_hands(30, {"R": {"index": (0.75, 0.30)}})  # L disappears
    assert rig.engine.pending is None
    assert rig.engine.strings == []
    assert any(e.kind == "create/cancel" and e.detail.get("reason") == "lost" for e in rig.events)


def test_recovery_with_open_hand_cancels_without_fake_release(cfg):
    rig = Rig(cfg)
    hands = {"L": {"index": (0.25, 0.30)}, "R": {"index": (0.75, 0.30)}}
    rig.hold_hands(2, hands)
    assert rig.engine.pending is not None
    rig.hold_hands(8, {"R": {"index": (0.75, 0.30)}})  # L lost briefly (< grace)
    assert rig.engine.pending is not None
    # L returns already open
    open_hands = {"L": {"index": (0.25, 0.30), "ratio": 1.0}, "R": {"index": (0.75, 0.30)}}
    rig.hold_hands(4, open_hands)
    assert rig.engine.strings == []
    assert rig.engine.pending is None
    reasons = [e.detail.get("reason") for e in rig.events if e.kind == "create/cancel"]
    assert "recovered_open" in reasons
    assert "create/commit" not in rig.kinds()


def test_edit_ends_on_loss_keeping_last_valid_position(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    rig.hold_hands(2, {"L": {"index": (0.30, 0.50)}})
    rig.hold_hands(3, {"L": {"index": (0.36, 0.55)}})
    last = string.p0.copy()
    rig.hold_hands(30, {"R": {"index": (0.80, 0.20)}})  # editing hand lost
    assert rig.engine.editing == {}
    assert rig.engine.occ == {}
    assert np.allclose(string.p0, last)
    assert any(e.kind == "edit/end" and e.detail.get("reason") == "lost" for e in rig.events)


def test_no_cross_loss_pluck_segment(cfg):
    """A recovered fingertip must not draw a segment from its pre-loss position."""
    cfg_ = cfg
    motion = HandMotionTracker(cfg_)
    aspect = 720.0 / 1280.0
    before = landmarks_for((0.2, 0.2), 1.0, 0.1, aspect)
    after = landmarks_for((0.8, 0.8), 1.0, 0.1, aspect)
    obs_before = [HandObservation("Left", 0.9, before)]
    obs_after = [HandObservation("Left", 0.9, after)]
    motion.update(obs_before, 0.0, DT, aspect)
    motion.update(obs_before, DT, DT, aspect)
    inputs = motion.update(obs_after, 20.0, 20.0, aspect)  # long gap + big jump
    left = [h for h in inputs if h.hand_id == "L"][0]
    assert left.prev_index_tip is None or not left.valid
    assert left.valid is False


def test_identity_swap_pauses_interaction(cfg):
    cfg_ = cfg
    motion = HandMotionTracker(cfg_)
    aspect = 720.0 / 1280.0
    l = [HandObservation("Left", 0.9, landmarks_for((0.15, 0.30), 1.0, 0.1, aspect))]
    r = [HandObservation("Right", 0.9, landmarks_for((0.55, 0.30), 1.0, 0.1, aspect))]
    motion.update(l + r, 0.0, DT, aspect)
    motion.update(l + r, DT, DT, aspect)
    # only one hand is seen, and it appears exactly where the other hand was
    swapped = motion.update([HandObservation("Left", 0.9, landmarks_for((0.55, 0.30), 1.0, 0.1, aspect))], 2 * DT, DT, aspect)
    assert motion.identity_events > 0
    assert all(not h.valid for h in swapped)


def test_close_hands_are_identity_ambiguous(cfg):
    cfg_ = cfg
    motion = HandMotionTracker(cfg_)
    aspect = 720.0 / 1280.0
    close = [
        HandObservation("Left", 0.9, landmarks_for((0.50, 0.50), 1.0, 0.1, aspect)),
        HandObservation("Right", 0.9, landmarks_for((0.52, 0.50), 1.0, 0.1, aspect)),
    ]
    motion.update(close, 0.0, DT, aspect)
    inputs = motion.update(close, DT, DT, aspect)
    assert all(not h.valid for h in inputs)


def test_lost_is_not_a_release(cfg):
    rig = Rig(cfg)
    hands = {"L": {"index": (0.25, 0.30)}, "R": {"index": (0.75, 0.30)}}
    rig.hold_hands(2, hands)
    assert rig.engine.pending is not None
    rig.hold_hands(5, {"R": {"index": (0.75, 0.30)}})  # L lost: no release event
    assert "create/commit" not in rig.kinds()
    assert rig.motion.tracks["L"].pinch_active is True  # pinch state is frozen, not released


def test_samples_since_transition_blocks_immediate_pluck(cfg):
    rig = Rig(cfg)
    add_string(rig.engine, (0.2, 0.5), (0.8, 0.5), cfg)
    rig.step(hands={"R": {"index": (0.5, 0.4), "ratio": 1.0}})
    # first continuous frame after appearance: samples_since_transition == 1
    rig.step(hands={"R": {"index": (0.5, 0.6), "ratio": 1.0}})
    assert len(rig.plucks) == 1
    # a hand that has just switched state may not pluck on that same sample
    hand = make_hand("R", index_tip=(0.5, 0.6), prev_index_tip=(0.5, 0.4), samples=0)
    assert rig.engine.update([hand], 99.0, DT).plucks == []
