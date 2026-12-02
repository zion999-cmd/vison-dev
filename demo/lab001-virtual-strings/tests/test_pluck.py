"""Pluck detection (spec 4.4): true crossings only, per-hand debounce, polyphony."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import add_string, make_hand
from src.string_engine import StringEngine

DT = 1.0 / 30.0


def _engine(cfg, *segments) -> StringEngine:
    eng = StringEngine(cfg)
    for p0, p1 in segments:
        add_string(eng, p0, p1, cfg)
    return eng


def test_horizontal_string_is_plucked(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    hand = make_hand("R", index_tip=(0.5, 0.6), prev_index_tip=(0.5, 0.4))
    res = eng.update([hand], DT, DT)
    assert len(res.plucks) == 1
    assert res.plucks[0].u == pytest.approx(0.5)
    assert 0.0 < res.plucks[0].force <= 1.0


def test_vertical_string_is_plucked(cfg):
    eng = _engine(cfg, ((0.5, 0.2), (0.5, 0.8)))
    hand = make_hand("L", index_tip=(0.7, 0.5), prev_index_tip=(0.3, 0.5))
    assert len(eng.update([hand], DT, DT).plucks) == 1


def test_diagonal_string_is_plucked(cfg):
    eng = _engine(cfg, ((0.2, 0.2), (0.8, 0.8)))
    hand = make_hand("R", index_tip=(0.8, 0.2), prev_index_tip=(0.2, 0.8))
    assert len(eng.update([hand], DT, DT).plucks) == 1


def test_parallel_motion_does_not_pluck(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    hand = make_hand("R", index_tip=(0.6, 0.5), prev_index_tip=(0.25, 0.5))
    assert eng.update([hand], DT, DT).plucks == []


def test_extension_line_intersection_does_not_pluck(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.4, 0.5)))
    hand = make_hand("R", index_tip=(0.7, 0.6), prev_index_tip=(0.7, 0.4))
    assert eng.update([hand], DT, DT).plucks == []


def test_stopping_short_of_the_string_does_not_pluck(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    hand = make_hand("R", index_tip=(0.5, 0.45), prev_index_tip=(0.5, 0.35))
    assert eng.update([hand], DT, DT).plucks == []


def test_static_fingertip_does_not_pluck(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    hand = make_hand("R", index_tip=(0.5, 0.5), prev_index_tip=(0.5, 0.5), velocity=(0, 0))
    assert eng.update([hand], DT, DT).plucks == []


def test_below_min_normal_speed_does_not_pluck(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    hand = make_hand("R", index_tip=(0.5, 0.5005), prev_index_tip=(0.5, 0.4995))
    assert eng.update([hand], DT, DT).plucks == []


def test_pinching_hand_does_not_pluck(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    hand = make_hand("R", index_tip=(0.5, 0.6), prev_index_tip=(0.5, 0.4), pinch_active=True)
    assert eng.update([hand], DT, DT).plucks == []


def test_lost_hand_does_not_pluck(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    hand = make_hand("R", index_tip=(0.5, 0.6), prev_index_tip=(0.5, 0.4), lost=True)
    assert eng.update([hand], DT, DT).plucks == []


def test_long_frame_gap_does_not_pluck(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    hand = make_hand("R", index_tip=(0.5, 0.6), prev_index_tip=(0.5, 0.4), dt=0.5)
    assert eng.update([hand], 0.5, 0.5).plucks == []


def test_fast_sweep_hits_every_string_in_trajectory_order(cfg):
    eng = _engine(cfg, ((0.2, 0.25), (0.8, 0.25)), ((0.2, 0.50), (0.8, 0.50)), ((0.2, 0.75), (0.8, 0.75)))
    ids = [s.id for s in eng.strings]
    hand = make_hand("R", index_tip=(0.5, 0.9), prev_index_tip=(0.5, 0.1))
    res = eng.update([hand], DT, DT)
    assert [p.string_id for p in res.plucks] == ids
    assert len(res.plucks) == 3


def test_two_hands_pluck_polyphonically_in_one_frame(cfg):
    eng = _engine(cfg, ((0.1, 0.5), (0.45, 0.5)), ((0.55, 0.5), (0.9, 0.5)))
    left = make_hand("L", index_tip=(0.25, 0.4), prev_index_tip=(0.25, 0.6))
    right = make_hand("R", index_tip=(0.7, 0.6), prev_index_tip=(0.7, 0.4))
    res = eng.update([left, right], DT, DT)
    assert len(res.plucks) == 2
    assert {p.hand_id for p in res.plucks} == {"L", "R"}


def test_debounce_and_rearm(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    t = DT
    first = eng.update([make_hand("R", index_tip=(0.5, 0.6), prev_index_tip=(0.5, 0.4))], t, DT)
    assert len(first.plucks) == 1
    # straight back through the same string while still in the debounce zone
    t += DT
    back = eng.update([make_hand("R", index_tip=(0.5, 0.4), prev_index_tip=(0.5, 0.6))], t, DT)
    assert back.plucks == []
    # move away from the string: this re-arms the pair
    t += DT
    away = eng.update([make_hand("R", index_tip=(0.5, 0.15), prev_index_tip=(0.5, 0.35))], t, DT)
    assert away.plucks == []
    # a new crossing is allowed again
    t += DT
    again = eng.update([make_hand("R", index_tip=(0.5, 0.6), prev_index_tip=(0.5, 0.45))], t, DT)
    assert len(again.plucks) == 1


def test_rearm_requires_both_time_and_distance(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    t = DT
    eng.update([make_hand("R", index_tip=(0.5, 0.55), prev_index_tip=(0.5, 0.45))], t, DT)
    state = eng._pluck_state[("R", eng.strings[0].id)]
    assert state["armed"] is False
    # still within rearm distance, but plenty of time has passed
    t += 0.5
    eng.update([make_hand("R", index_tip=(0.5, 0.505), prev_index_tip=(0.5, 0.5))], t, DT)
    assert eng._pluck_state[("R", eng.strings[0].id)]["armed"] is False


def test_slow_and_fast_plucks_map_to_different_force(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    slow = make_hand("R", index_tip=(0.5, 0.52), prev_index_tip=(0.5, 0.48))
    fast = make_hand("L", index_tip=(0.5, 0.75), prev_index_tip=(0.5, 0.25))
    res = eng.update([slow, fast], DT, DT)
    assert len(res.plucks) == 2
    by_hand = {p.hand_id: p for p in res.plucks}
    assert by_hand["R"].force < by_hand["L"].force
    assert by_hand["R"].speed < by_hand["L"].speed
    assert by_hand["L"].force > 0.95


def test_pluck_records_full_event_payload(cfg):
    eng = _engine(cfg, ((0.2, 0.5), (0.8, 0.5)))
    res = eng.update([make_hand("R", index_tip=(0.5, 0.6), prev_index_tip=(0.5, 0.4))], DT, DT)
    pluck = res.plucks[0]
    assert pluck.length == pytest.approx(0.6)
    assert np.isclose(pluck.freq, cfg.strings.freq_k / pluck.length)
    assert pluck.point.shape == (2,)
    assert 0.0 <= pluck.force <= 1.0
    assert pluck.speed > 0.0
