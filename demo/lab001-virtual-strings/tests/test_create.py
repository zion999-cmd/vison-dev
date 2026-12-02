"""Two-hand creation transaction (spec 4.2) and its arming rules."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import Rig
from src.palette import saturation_of

FAR_APART = {"L": {"index": (0.30, 0.30)}, "R": {"index": (0.70, 0.30)}}


def test_two_hand_pinch_starts_creation(cfg):
    rig = Rig(cfg)
    rig.hold_hands(6, FAR_APART)  # pinch needs 4 of 5 evidence samples
    assert rig.engine.pending is not None
    assert rig.engine.strings == []
    assert rig.kinds().count("create/start") == 1
    # endpoints are the two pinch centres
    assert np.allclose(rig.engine.pending.p0, [0.30, 0.30])
    assert np.allclose(rig.engine.pending.p1, [0.70, 0.30])


def test_release_by_either_hand_commits_exactly_one_string(cfg):
    rig = Rig(cfg)
    rig.hold_hands(6, FAR_APART)
    # both hands still pinched: nothing is committed and never re-created
    rig.hold_hands(10, FAR_APART)
    assert len(rig.engine.strings) == 0
    assert rig.kinds().count("create/start") == 1

    # right hand actively opens -> commit
    release = dict(FAR_APART)
    release["R"] = {"index": (0.70, 0.30), "ratio": 1.0}
    rig.hold_hands(6, release)
    assert len(rig.engine.strings) == 1
    assert rig.kinds().count("create/commit") == 1

    # a hand that never released cannot start a new creation
    rig.hold_hands(10, FAR_APART)
    assert len(rig.engine.strings) == 1
    assert rig.kinds().count("create/start") == 1


def test_release_uses_last_valid_pinch_position(cfg):
    rig = Rig(cfg)
    rig.hold_hands(6, FAR_APART)
    rig.hold_hands(2, {"L": {"index": (0.35, 0.35)}, "R": {"index": (0.75, 0.35)}})
    # open BOTH hands: the opening motion must not move the endpoints
    release = {"L": {"index": (0.20, 0.20), "ratio": 1.0}, "R": {"index": (0.90, 0.20), "ratio": 1.0}}
    rig.hold_hands(6, release)
    assert len(rig.engine.strings) == 1
    s = rig.engine.strings[0]
    assert np.allclose(s.p0, [0.35, 0.35], atol=1e-6)
    assert np.allclose(s.p1, [0.75, 0.35], atol=1e-6)


def test_too_short_string_is_cancelled(cfg):
    rig = Rig(cfg)
    close = {"L": {"index": (0.50, 0.30)}, "R": {"index": (0.54, 0.30)}}
    rig.hold_hands(6, close)
    assert rig.engine.pending is not None
    release = {"L": {"index": (0.50, 0.30), "ratio": 1.0}, "R": {"index": (0.54, 0.30), "ratio": 1.0}}
    rig.hold_hands(6, release)
    assert rig.engine.strings == []
    assert "create/cancel" in rig.kinds()
    assert "create/commit" not in rig.kinds()


def test_arbitrary_angle_and_length(cfg):
    rig = Rig(cfg)
    hands = {"L": {"index": (0.20, 0.20)}, "R": {"index": (0.50, 0.60)}}
    rig.hold_hands(6, hands)
    release = {"L": {"index": (0.20, 0.20), "ratio": 1.0}, "R": {"index": (0.50, 0.60), "ratio": 1.0}}
    rig.hold_hands(6, release)
    assert len(rig.engine.strings) == 1
    s = rig.engine.strings[0]
    assert np.allclose(s.p0, [0.20, 0.20], atol=1e-6)
    assert np.allclose(s.p1, [0.50, 0.60], atol=1e-6)
    assert s.length == pytest.approx(float(np.hypot(0.30, 0.40)))


def test_color_is_chosen_once_and_kept(cfg):
    rig = Rig(cfg, seed=0)
    rig.hold_hands(6, FAR_APART)
    color_at_creation = rig.engine.pending.color
    sat, val = saturation_of(color_at_creation)  # golden-angle generator
    assert sat >= 0.80 and val >= 0.90
    rig.hold_hands(5, {"L": {"index": (0.20, 0.40)}, "R": {"index": (0.80, 0.40)}})
    assert rig.engine.pending.color == color_at_creation  # not re-randomised while dragging
    release = {"L": {"index": (0.20, 0.40), "ratio": 1.0}, "R": {"index": (0.80, 0.40), "ratio": 1.0}}
    rig.hold_hands(6, release)
    assert rig.engine.strings[0].color == color_at_creation


def test_many_strings_are_allowed(cfg):
    rig = Rig(cfg)
    for i in range(12):
        y = 0.05 + 0.07 * i
        hands = {"L": {"index": (0.10, y)}, "R": {"index": (0.90, y)}}
        # median-5 pinch filter: a fresh pinch after an open phase needs ~5 frames
        rig.hold_hands(6, hands)
        release = {"L": {"index": (0.10, y), "ratio": 1.0}, "R": {"index": (0.90, y), "ratio": 1.0}}
        rig.hold_hands(8, release)
    assert len(rig.engine.strings) == 12
    assert len({s.id for s in rig.engine.strings}) == 12
