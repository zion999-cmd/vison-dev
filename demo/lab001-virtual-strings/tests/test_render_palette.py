"""R02 §5 (colors) and §6 (skeleton / gauge / debug rendering)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import Rig, add_string, make_hand
from src.camera import ViewTransform
from src.palette import GOLDEN_ANGLE, ColorPalette, bgr_to_hue, hsv_to_bgr, saturation_of
from src.renderer import HAND_SKELETON, Renderer
from src.string_engine import StringEngine


# ------------------------------------------------------------------- colors
def _hue_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def test_golden_angle_hues_are_distinct():
    palette = ColorPalette(saturation=0.95, value=1.0, seed=17.0)
    colors = palette.peek(10)
    hues = [bgr_to_hue(c) for c in colors]
    gaps = [_hue_gap(hues[i], hues[j]) for i in range(len(hues)) for j in range(i + 1, len(hues))]
    assert min(gaps) > 12.0, f"near-duplicate hues: {sorted(gaps)[:5]}"
    # adjacent creations must differ the most
    adjacent = [_hue_gap(hues[i], hues[i + 1]) for i in range(len(hues) - 1)]
    assert min(adjacent) > 60.0
    assert GOLDEN_ANGLE == pytest.approx(137.507764, abs=1e-3)


def test_colors_are_saturated_and_bright():
    palette = ColorPalette(saturation=0.95, value=1.0, seed=3.0)
    for color in palette.peek(10):
        s, v = saturation_of(color)
        assert 0.80 <= s <= 1.0
        assert 0.90 <= v <= 1.0


def test_hsv_to_bgr_is_correct_ordered():
    assert hsv_to_bgr(0.0, 1.0, 1.0) == (0, 0, 255)  # red
    assert hsv_to_bgr(120.0, 1.0, 1.0) == (0, 255, 0)  # green
    assert hsv_to_bgr(240.0, 1.0, 1.0) == (255, 0, 0)  # blue
    assert hsv_to_bgr(0.0, 0.0, 1.0) == (255, 255, 255)  # white


def test_palette_is_deterministic_and_seeded():
    a = ColorPalette(seed=42.0)
    b = ColorPalette(seed=42.0)
    assert a.peek(6) == b.peek(6)
    c = ColorPalette(seed=43.0)
    assert a.peek(6) != c.peek(6)


def test_string_color_is_chosen_once_and_stable(cfg):
    cfg.strings.color_seed = 5.0
    engine = StringEngine(cfg)
    rig = Rig(cfg)
    rig.engine = engine
    rig.hold_hands(7, {"L": {"index": (0.20, 0.30)}, "R": {"index": (0.80, 0.30)}})
    preview_color = rig.engine.pending.color
    rig.hold_hands(6, {"L": {"index": (0.20, 0.30), "ratio": 1.0},
                       "R": {"index": (0.80, 0.30), "ratio": 1.0}})
    assert len(rig.engine.strings) == 1
    assert rig.engine.strings[0].color == preview_color  # preview == commit
    # and it never changes afterwards (no per-frame randomisation)
    renderer = Renderer(cfg, ViewTransform.fit((720, 1280, 3), (640, 360), True))
    canvas = np.zeros((360, 640, 3), np.uint8)
    for t in (0.0, 0.3, 0.9):
        renderer.draw(canvas, rig.engine, [], {}, t)
        assert rig.engine.strings[0].color == preview_color


def test_ten_strings_get_ten_distinct_colors(cfg):
    cfg.strings.color_seed = 11.0
    engine = StringEngine(cfg)
    colors = [engine._pick_color() for _ in range(10)]
    hues = [bgr_to_hue(c) for c in colors]
    assert len(set(colors)) == 10
    gaps = [_hue_gap(hues[i], hues[j]) for i in range(10) for j in range(i + 1, 10)]
    assert min(gaps) > 12.0


# ----------------------------------------------------------------- skeleton
def _hand_with_distinct_joints(slot="L", pinch=False):
    pts = np.zeros((21, 2))
    for i in range(21):
        pts[i] = (0.20 + 0.03 * (i % 5), 0.15 + 0.02 * (i // 5))
    hand = make_hand(slot, index_tip=pts[8], landmarks=pts, pinch_active=pinch,
                     pinch_confident=pinch)
    return hand, pts


def test_skeleton_is_on_by_default_and_covers_all_landmarks(cfg):
    assert cfg.render.show_skeleton is True
    connected = set()
    for a, b in HAND_SKELETON:
        connected.update((a, b))
    assert connected == set(range(21)), "skeleton must connect every landmark"
    assert len(HAND_SKELETON) >= 20  # palm + four fingers + thumb


def test_skeleton_lines_are_drawn_and_can_be_hidden(cfg):
    transform = ViewTransform.fit((720, 1280, 3), (1280, 720), True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False
    hand, pts = _hand_with_distinct_joints()
    mid = renderer._px(0.5 * (pts[17] + pts[18]))
    canvas = np.zeros((720, 1280, 3), np.uint8)
    out = renderer.draw(canvas, Rig(cfg).engine, [hand], {}, 0.0)
    assert out[mid[1], mid[0]].sum() > 0, "skeleton edge 17-18 not drawn"

    renderer.show_skeleton = False
    out2 = renderer.draw(np.zeros((720, 1280, 3), np.uint8), Rig(cfg).engine, [hand], {}, 0.0)
    assert out2[mid[1], mid[0]].sum() == 0, "skeleton must disappear when toggled off"
    # the interaction gauge stays visible even without the skeleton
    gauge = renderer._px(0.5 * (pts[4] + pts[8]))
    assert out2[gauge[1], gauge[0]].sum() > 0


def test_lost_hand_does_not_render_a_live_skeleton(cfg):
    transform = ViewTransform.fit((720, 1280, 3), (1280, 720), True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False
    hand, pts = _hand_with_distinct_joints()
    hand.lost = True
    hand.observed = False
    hand.index_tip = pts[8]
    out = renderer.draw(np.zeros((720, 1280, 3), np.uint8), Rig(cfg).engine, [hand], {}, 0.0)
    # no joint marker and no skeleton line may be painted for a lost hand
    hand_color = np.array([255, 200, 60])  # HAND_COLORS["L"] for a left hand
    matches = int(np.sum(np.all(np.abs(out.astype(int) - hand_color) <= 6, axis=2)))
    assert matches <= 2, f"{matches} hand-coloured pixels drawn for a lost hand"


def test_gauge_uses_explicit_states(cfg):
    transform = ViewTransform.fit((720, 1280, 3), (1280, 720), True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False
    hand, pts = _hand_with_distinct_joints()
    gauge = renderer._px(0.25 * pts[4] + 0.75 * pts[8])

    def colour(state_hand):
        out = renderer.draw(np.zeros((720, 1280, 3), np.uint8), Rig(cfg).engine, [state_hand], {}, 0.0)
        b, g, r = (int(v) for v in out[gauge[1], gauge[0]])
        return b, g, r

    open_hand, _ = _hand_with_distinct_joints()
    open_hand.pinch_active = False
    open_hand.pinch_confident = False
    open_hand.pinch_phase = "open"
    open_col = colour(open_hand)

    pinched, _ = _hand_with_distinct_joints()
    pinched.pinch_active = True
    pinched.pinch_confident = True
    pinched.pinch_phase = "pinched"
    pinched_col = colour(pinched)

    invalid, _ = _hand_with_distinct_joints()
    invalid.pinch_active = False
    invalid.measurement_valid = False
    invalid.invalid_reason = "palm_too_small"
    invalid_col = colour(invalid)

    assert pinched_col[1] > pinched_col[2], "PINCHED must be green-dominant"
    assert invalid_col[2] > invalid_col[1], "INVALID must be red-dominant"
    assert open_col != pinched_col and open_col != invalid_col
    assert open_hand.gauge_state == "OPEN"
    assert pinched.gauge_state == "PINCHED"
    assert invalid.gauge_state == "INVALID"


def test_debug_overlay_adds_numeric_text(cfg):
    transform = ViewTransform.fit((720, 1280, 3), (1280, 720), True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False
    hand, _pts = _hand_with_distinct_joints()
    plain = renderer.draw(np.zeros((720, 1280, 3), np.uint8), Rig(cfg).engine, [hand], {}, 0.0)
    renderer.show_debug = True
    debugged = renderer.draw(np.zeros((720, 1280, 3), np.uint8), Rig(cfg).engine, [hand], {}, 0.0)
    assert int(debugged.sum()) > int(plain.sum()), "debug overlay drew nothing"


# ------------------------------------------------------------------- pitch
def test_frequency_decreases_with_length(cfg):
    engine = StringEngine(cfg)
    freqs = []
    for length in (0.8, 0.5, 0.3, 0.1):
        s = add_string(engine, (0.1, 0.5), (0.1 + length, 0.5), cfg)
        freqs.append(s.frequency(cfg))
    assert freqs == sorted(freqs)


def test_frequency_clamps_and_uses_one_shared_scale(cfg):
    engine = StringEngine(cfg)
    long_string = add_string(engine, (0.0, 0.5), (5.0, 0.5), cfg)
    short_string = add_string(engine, (0.0, 0.5), (0.0005, 0.5), cfg)
    assert long_string.frequency(cfg) == cfg.strings.freq_min
    assert short_string.frequency(cfg) == cfg.strings.freq_max
    horizontal = add_string(engine, (0.2, 0.3), (0.8, 0.3), cfg)
    before = horizontal.frequency(cfg)
    engine.remap_aspect(720 / 1280, 1.0)
    assert math.isclose(horizontal.frequency(cfg), before, rel_tol=1e-9)


def test_remap_aspect_keeps_relative_screen_position(cfg):
    engine = StringEngine(cfg)
    s = add_string(engine, (0.2, 0.3), (0.8, 0.3), cfg)
    old, new = 720 / 1280, 900 / 1440
    v_before = s.p0[1] / old
    engine.remap_aspect(old, new)
    assert math.isclose(s.p0[1] / new, v_before, rel_tol=1e-9)
    assert math.isclose(s.p0[0], 0.2, rel_tol=1e-12)
