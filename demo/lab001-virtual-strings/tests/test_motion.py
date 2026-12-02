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
    enter, exit_ = cfg.gesture.pinch_enter, cfg.gesture.pinch_exit
    band = 0.5 * (enter + exit_)
    # a ratio inside the hysteresis band must never start a pinch
    rig.hold_hands(6, {"L": {"index": (0.5, 0.5), "ratio": band}})
    assert rig.motion.tracks["L"].detector.confirmed is False
    rig.hold_hands(6, {"L": {"index": (0.5, 0.5), "ratio": enter * 0.5}})
    assert rig.motion.tracks["L"].detector.confirmed is True
    rig.hold_hands(6, {"L": {"index": (0.5, 0.5), "ratio": band}})
    assert rig.motion.tracks["L"].detector.confirmed is True  # still inside the band
    rig.hold_hands(6, {"L": {"index": (0.5, 0.5), "ratio": exit_ * 1.3}})
    assert rig.motion.tracks["L"].detector.confirmed is False


def _foreshortened_obs(ratio_2d: float, ratio_3d: float, aspect: float = 720.0 / 1280.0):
    """A hand whose 2-D and 3-D pinch ratios disagree (finger pointing at the camera)."""
    from src.hand_tracker import HandObservation

    palm2d = 0.10
    pts = landmarks_for((0.5, 0.30), ratio_2d, palm2d, aspect)  # canvas-normalised
    pts[:, 1] /= aspect  # back to world-ish for the 3-D copy
    palm3d = 0.090
    world = np.tile(np.array([0.5, 0.30, 0.0]), (21, 1))
    world[0] = np.array([0.5, 0.30, 0.0])
    world[9] = np.array([0.5, 0.30 + palm3d, 0.0])
    world[8] = np.array([0.5, 0.30 + palm3d * 0.8, 0.0])
    world[4] = world[8] + np.array([ratio_3d * palm3d, 0.0, 0.0])
    pts2d = landmarks_for((0.5, 0.30), ratio_2d, palm2d, aspect)
    return [HandObservation("Left", 0.95, pts2d, world_landmarks=world)]


def test_world3d_space_ignores_a_2d_foreshortening_false_pinch(cfg):
    from src.hand_motion import HandMotionTracker

    obs = _foreshortened_obs(ratio_2d=0.10, ratio_3d=0.80)  # 2-D says pinch, 3-D says open
    aspect = 720.0 / 1280.0

    motion_2d = HandMotionTracker(cfg)
    for i in range(8):
        motion_2d.update(obs, i * 0.033, 0.033, aspect)
    assert motion_2d.tracks["L"].detector.confirmed is True  # the old behaviour

    cfg.gesture.pinch_space = "world3d"
    motion_3d = HandMotionTracker(cfg)
    for i in range(8):
        motion_3d.update(obs, i * 0.033, 0.033, aspect)
    assert motion_3d.tracks["L"].detector.confirmed is False
    assert (motion_3d.tracks["L"].features.ratio_3d or 0.0) > 0.5


def test_pinch_judgement_pauses_on_invalid_palm_scale(cfg):
    rig = Rig(cfg)
    rig.hold_hands(4, {"L": {"index": (0.5, 0.5), "ratio": 0.2, "palm": 0.01}})
    assert rig.motion.tracks["L"].detector.confirmed is False  # palm too small to judge


def test_lost_hand_cancels_pending_creation(cfg):
    rig = Rig(cfg)
    hands = {"L": {"index": (0.25, 0.30)}, "R": {"index": (0.75, 0.30)}}
    rig.hold_hands(7, hands)
    assert rig.engine.pending is not None
    rig.hold_hands(30, {"R": {"index": (0.75, 0.30)}})  # L disappears
    assert rig.engine.pending is None
    assert rig.engine.strings == []
    assert any(e.kind == "create/cancel" and e.detail.get("reason") == "lost" for e in rig.events)


def test_recovery_with_open_hand_cancels_without_fake_release(cfg):
    rig = Rig(cfg)
    hands = {"L": {"index": (0.25, 0.30)}, "R": {"index": (0.75, 0.30)}}
    rig.hold_hands(7, hands)
    assert rig.engine.pending is not None
    rig.hold_hands(8, {"R": {"index": (0.75, 0.30)}})  # L lost briefly (< grace)
    assert rig.engine.pending is not None
    # L returns already open
    open_hands = {"L": {"index": (0.25, 0.30), "ratio": 1.0}, "R": {"index": (0.75, 0.30)}}
    rig.hold_hands(6, open_hands)
    assert rig.engine.strings == []
    assert rig.engine.pending is None
    reasons = [e.detail.get("reason") for e in rig.events if e.kind == "create/cancel"]
    assert "recovered_open" in reasons
    assert "create/commit" not in rig.kinds()


def test_edit_ends_on_loss_keeping_last_valid_position(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    rig.hold_hands(7, {"L": {"index": (0.30, 0.50)}})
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
    rig.hold_hands(7, hands)
    assert rig.engine.pending is not None
    rig.hold_hands(5, {"R": {"index": (0.75, 0.30)}})  # L lost: no release event
    assert "create/commit" not in rig.kinds()
    assert rig.motion.tracks["L"].detector.confirmed is True  # pinch state is frozen, not released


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


def test_jittering_ratio_does_not_fake_a_pinch(cfg):
    """Live report: "the fingers were not together yet but it said pinched".

    Measured cause: with a ~40 px palm the ratio jumps between "touching" and
    "open" on alternate frames. Half the frames being low must not be enough.
    """
    rig = Rig(cfg)
    for i in range(12):
        ratio = 0.9 if i % 2 == 0 else cfg.gesture.pinch_enter * 0.5
        rig.step(hands={"L": {"index": (0.5, 0.5), "ratio": ratio}})
    assert rig.motion.tracks["L"].detector.confirmed is False
    assert rig.engine.pending is None


def test_two_low_frames_out_of_five_do_not_fake_a_pinch(cfg):
    rig = Rig(cfg)
    rig.hold_hands(6, {"L": {"index": (0.5, 0.5), "ratio": 0.9}})
    for _ in range(2):
        rig.step(hands={"L": {"index": (0.5, 0.5), "ratio": cfg.gesture.pinch_enter * 0.5}})
    rig.hold_hands(4, {"L": {"index": (0.5, 0.5), "ratio": 0.9}})
    assert rig.motion.tracks["L"].detector.confirmed is False


def test_real_pinch_is_still_detected_quickly(cfg):
    rig = Rig(cfg)
    rig.hold_hands(6, {"L": {"index": (0.5, 0.5), "ratio": 0.9}})
    frames_until_pinch = None
    for i in range(10):
        rig.step(hands={"L": {"index": (0.5, 0.5), "ratio": cfg.gesture.pinch_enter * 0.4}})
        if rig.motion.tracks["L"].detector.confirmed:
            frames_until_pinch = i + 1
            break
    assert frames_until_pinch is not None, "a genuine pinch must register"
    assert frames_until_pinch <= 7, f"pinch latency too high: {frames_until_pinch} frames"
