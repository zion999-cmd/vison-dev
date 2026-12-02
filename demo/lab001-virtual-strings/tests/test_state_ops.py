"""C / Z semantics (spec 8) must leave no stale occupancy or interaction state."""

from __future__ import annotations

import numpy as np

from conftest import Rig, add_string

FAR = {"L": {"index": (0.25, 0.30)}, "R": {"index": (0.75, 0.30)}}


def test_clear_all_removes_everything(cfg):
    rig = Rig(cfg)
    rig.hold_hands(7, FAR)
    rig.hold_hands(6, {"L": {"index": (0.25, 0.30), "ratio": 1.0}, "R": {"index": (0.75, 0.30), "ratio": 1.0}})
    string = add_string(rig.engine, (0.2, 0.6), (0.8, 0.6), cfg)
    rig.hold_hands(6, {"L": {"index": (0.2, 0.6)}, "R": {"index": (0.75, 0.30), "ratio": 1.0}})
    assert rig.engine.editing or rig.engine.pending is not None

    events = rig.engine.clear_all(ts=10.0)
    assert rig.engine.strings == []
    assert rig.engine.editing == {}
    assert rig.engine.occ == {}
    assert rig.engine._pluck_state == {}
    assert rig.engine.pending is None
    assert rig.engine._state({}) == "IDLE"
    assert any(e.kind == "strings/clear" for e in events)
    assert string.id not in [s.id for s in rig.engine.strings]


def test_clear_during_creation_does_not_restart_it(cfg):
    rig = Rig(cfg)
    rig.hold_hands(7, FAR)
    assert rig.engine.pending is not None
    rig.engine.clear_all(ts=5.0)
    rig.hold_hands(10, FAR)  # both hands still pinched, no new pinch event
    assert rig.engine.pending is None
    assert rig.engine.strings == []
    assert rig.kinds().count("create/start") == 1


def test_undo_removes_only_the_latest_string(cfg):
    rig = Rig(cfg)
    first = add_string(rig.engine, (0.1, 0.2), (0.9, 0.2), cfg, ts=1.0)
    second = add_string(rig.engine, (0.1, 0.4), (0.9, 0.4), cfg, ts=2.0)
    rig.engine.undo_last(ts=3.0)
    assert [s.id for s in rig.engine.strings] == [first.id]
    rig.engine.undo_last(ts=4.0)
    assert rig.engine.strings == []
    assert rig.engine.undo_last(ts=5.0) == []  # nothing left to undo


def test_undo_releases_occupancy_and_edit(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.3, 0.5), (0.7, 0.5), cfg)
    rig.hold_hands(7, {"L": {"index": (0.3, 0.5)}})
    assert rig.engine.editing == {"L": (string.id, 0)}
    rig.engine.undo_last(ts=6.0)
    assert rig.engine.editing == {}
    assert rig.engine.occ == {}
    assert rig.engine.strings == []
    assert any(e.kind == "edit/end" and e.detail.get("reason") == "undo" for e in rig.engine.undo_last(ts=7.0)) is False

    # the hand can capture a new endpoint afterwards: no stale occupancy remains
    fresh = add_string(rig.engine, (0.3, 0.5), (0.7, 0.5), cfg, ts=8.0)
    rig.hold_hands(6, {"L": {"index": (0.3, 0.5), "ratio": 1.0}})
    rig.hold_hands(7, {"L": {"index": (0.3, 0.5)}})
    assert rig.engine.editing == {"L": (fresh.id, 0)}


def test_undo_clears_debounce_entries_for_the_removed_string(cfg):
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.2, 0.5), (0.8, 0.5), cfg)
    rig.step(hands={"R": {"index": (0.5, 0.4), "ratio": 1.0}})
    rig.step(hands={"R": {"index": (0.5, 0.6), "ratio": 1.0}})
    assert len(rig.plucks) == 1
    assert ("R", string.id) in rig.engine._pluck_state
    rig.engine.undo_last(ts=9.0)
    assert ("R", string.id) not in rig.engine._pluck_state


def test_strings_are_capped(cfg):
    cfg.interaction.max_strings = 3
    rig = Rig(cfg)
    for i in range(6):
        add_string(rig.engine, (0.1, 0.1 + 0.05 * i), (0.9, 0.1 + 0.05 * i), cfg, ts=float(i))
    rig.hold_hands(7, FAR)
    assert rig.engine.pending is None  # cap reached -> creation refused, no crash
