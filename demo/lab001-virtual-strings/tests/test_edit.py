"""Single-hand endpoint editing (spec 4.3), capture priority and occupancy."""

from __future__ import annotations

import numpy as np

from conftest import Rig, add_string


def _pinch_and_hold(rig: Rig, slot: str, point, frames: int = 7, other=None):
    hands = {slot: {"index": point}}
    if other is not None:
        hands.update(other)
    return rig.hold_hands(frames, hands)


def test_capture_nearest_endpoint_and_move_only_that_end(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    _pinch_and_hold(rig, "L", (0.31, 0.51))
    assert rig.engine.editing == {"L": (string.id, 0)}
    assert rig.engine.occ == {(string.id, 0): "L"}
    assert "edit/start" in rig.kinds()

    rig.hold_hands(3, {"L": {"index": (0.36, 0.58)}})
    assert np.allclose(string.p0, [0.36, 0.58], atol=1e-6)
    assert np.allclose(string.p1, [0.70, 0.50], atol=1e-6)  # other end untouched


def test_edit_updates_frequency(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    freq_before = string.frequency(cfg)
    _pinch_and_hold(rig, "L", (0.30, 0.50))
    rig.hold_hands(3, {"L": {"index": (0.55, 0.50)}})
    assert string.length < 0.2
    assert string.frequency(cfg) > freq_before


def test_edit_cannot_go_below_min_length_and_keeps_last_valid(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    _pinch_and_hold(rig, "L", (0.30, 0.50))
    rig.hold_hands(2, {"L": {"index": (0.60, 0.50)}})
    valid_position = string.p0.copy()
    assert np.allclose(valid_position, [0.60, 0.50])
    rig.hold_hands(3, {"L": {"index": (0.699, 0.50)}})  # 0.001 < min length
    assert np.allclose(string.p0, valid_position)  # last valid kept
    assert string.length >= cfg.interaction.min_string_len


def test_release_ends_edit_and_frees_occupancy(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    _pinch_and_hold(rig, "L", (0.30, 0.50))
    rig.hold_hands(3, {"L": {"index": (0.30, 0.50), "ratio": 1.0}})
    assert rig.engine.editing == {}
    assert rig.engine.occ == {}
    assert "edit/commit" in rig.kinds()
    assert rig.engine._state({}) == "IDLE"


def test_second_hand_cannot_take_the_same_endpoint(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    rig.engine.editing["L"] = (string.id, 0)
    rig.engine.occ[(string.id, 0)] = "L"
    # right hand pinches exactly on the busy endpoint
    rig.hold_hands(3, {"L": {"index": (0.30, 0.50)}, "R": {"index": (0.30, 0.50)}})
    assert rig.engine.editing == {"L": (string.id, 0)}
    assert rig.engine.pending is None
    assert rig.kinds().count("edit/start") == 0


def test_capture_beats_creation_and_is_mutually_exclusive(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    rig.hold_hands(7, {"L": {"index": (0.31, 0.50)}, "R": {"index": (0.69, 0.50)}})
    assert rig.engine.pending is None  # creation must not start while capturing
    assert len(rig.engine.editing) == 1  # only one edit at a time
    assert rig.engine.editing["L"] == (string.id, 0)


def test_capture_priority_is_by_distance_then_handedness(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    # both hands inside the capture radius, L is closer
    rig.hold_hands(7, {"L": {"index": (0.32, 0.50)}, "R": {"index": (0.66, 0.50)}})
    assert rig.engine.editing["L"] == (string.id, 0)


def test_endpoint_capture_respects_radius(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    far = cfg.interaction.capture_radius + 0.05
    rig.hold_hands(3, {"L": {"index": (0.30 + far, 0.50)}})
    assert rig.engine.editing == {}
    assert rig.engine.pending is None  # a lone hand cannot create either


def test_edited_string_does_not_pluck(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.30, 0.50), (0.70, 0.50), cfg)
    rig.engine.editing["L"] = (string.id, 0)
    rig.engine.occ[(string.id, 0)] = "L"
    rig.hold_hands(2, {"L": {"index": (0.30, 0.50)}})
    # the free right hand sweeps straight through the string under edit
    rig.step(hands={"L": {"index": (0.30, 0.50)}, "R": {"index": (0.50, 0.35), "ratio": 1.0}})
    rig.step(hands={"L": {"index": (0.30, 0.50)}, "R": {"index": (0.50, 0.65), "ratio": 1.0}})
    assert rig.plucks == []
