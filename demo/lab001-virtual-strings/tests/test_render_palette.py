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


def _gauge_samples(renderer, out, pts, n=40):
    """Colour of the drawn gauge pixels sampled along thumb->index."""
    a = np.array(pts[4], dtype=float)
    b = np.array(pts[8], dtype=float)
    found = []
    for i in range(1, n):
        u = i / n
        point = a + (b - a) * u
        px = renderer._px(point)
        y, x = px[1], px[0]
        patch = out[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3].reshape(-1, 3)
        if len(patch):
            found.append(patch[int(np.argmax(patch.sum(axis=1)))])
    return found


def _line_brightness(out, a_px, b_px, n):
    """Brightness of the exact pixels along a->b (no window, no smearing)."""
    a = np.array(a_px, dtype=float)
    b = np.array(b_px, dtype=float)
    values = []
    for i in range(n):
        p = a + (b - a) * (i / (n - 1))
        y, x = int(round(p[1])), int(round(p[0]))
        if 0 <= y < out.shape[0] and 0 <= x < out.shape[1]:
            values.append(int(out[y, x].max()))
        else:
            values.append(0)
    return values


def test_gauge_is_dashed_not_a_solid_line(cfg):
    """R04 §3.2: the thumb-index guide must read as a measurement line, not a string."""
    transform = ViewTransform.fit((720, 1280, 3), (1280, 720), True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False
    renderer.show_skeleton = False  # isolate the gauge from skeleton lines
    hand, pts = _hand_with_distinct_joints()
    pts[8] = pts[4] + np.array([0.30, 0.0])  # tips far apart: room for the pattern
    hand.landmarks = pts
    hand.index_tip = pts[8]
    out = renderer.draw(np.zeros((720, 1280, 3), np.uint8), Rig(cfg).engine, [hand], {}, 0.0)

    a = renderer._px(pts[4])
    b = renderer._px(pts[8])
    profile = _line_brightness(out, a, b, 400)[20:-20]  # skip the tip rings
    lit = [v > 25 for v in profile]
    runs = sum(1 for i in range(1, len(lit)) if lit[i] and not lit[i - 1])
    lit_fraction = sum(lit) / len(lit)
    assert runs >= 4, f"expected several dash marks, got {runs} lit runs"
    assert 0.2 <= lit_fraction <= 0.85, f"dash/gap ratio looks wrong: {lit_fraction:.2f} lit"


def test_gauge_colour_follows_explicit_state(cfg):
    transform = ViewTransform.fit((720, 1280, 3), (1280, 720), True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False

    def colour(hand):
        out = renderer.draw(np.zeros((720, 1280, 3), np.uint8), Rig(cfg).engine, [hand], {}, 0.0)
        samples = _gauge_samples(renderer, out, hand.landmarks)
        bright = [c for c in samples if c.sum() > 90]
        assert bright, "gauge drew nothing"
        return max(bright, key=lambda c: int(c[1]))

    pinched, _ = _hand_with_distinct_joints()
    pinched.pinch_active = True
    pinched.pinch_confident = True
    pinched.pinch_phase = "pinched"
    open_hand, _ = _hand_with_distinct_joints()
    open_hand.pinch_active = False
    open_hand.pinch_confident = False
    open_hand.pinch_phase = "open"

    pinched_col = colour(pinched)
    open_col = colour(open_hand)
    assert pinched.gauge_state == "PINCHED" and open_hand.gauge_state == "OPEN"
    assert pinched_col[1] > pinched_col[2], "PINCHED must be green-dominant"
    assert not (open_col[1] > open_col[2] + 40), "OPEN must not look pinched"


def test_invalid_or_lost_gauge_is_never_green(cfg):
    transform = ViewTransform.fit((720, 1280, 3), (1280, 720), True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False
    for state_setup in ("invalid", "lost"):
        hand, _pts = _hand_with_distinct_joints()
        if state_setup == "invalid":
            hand.pinch_active = False
            hand.measurement_valid = False
            hand.invalid_reason = "palm_too_small"
        else:
            hand.lost = True
            hand.observed = False
        out = renderer.draw(np.zeros((720, 1280, 3), np.uint8), Rig(cfg).engine, [hand], {}, 0.0)
        b = out[:, :, 0].astype(int)
        g = out[:, :, 1].astype(int)
        r = out[:, :, 2].astype(int)
        # "confidently pinched" green: G clearly above BOTH blue and red
        green = int(np.sum((g - np.maximum(b, r)) > 60))
        assert green == 0, f"{state_setup}: gauge/labels must not look confidently pinched"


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


# --------------------------------------------- R04 glow / multi-wave rendering
def _glow_scene(cfg, mode=3, strong=True, color=(80, 220, 255), bg=128):
    from src.string_engine import VString
    from src.vibration import amplitude_px_for_force, excite

    transform = ViewTransform.fit((720, 1280, 3), (1280, 720), True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False
    renderer.show_skeleton = False
    renderer.line_mode = mode
    renderer.strong_glow = strong
    engine = Rig(cfg).engine
    string = VString(
        id=1,
        p0=np.array([0.20, 0.30]),
        p1=np.array([0.80, 0.30]),
        color=color,
        created_ts=0.0,
    )
    amp = amplitude_px_for_force(1.0, cfg.vibration) / cfg.vibration.reference_width_px
    string.vibration = excite(cfg.vibration, None, 163.0, amp, 0.0, string.length)
    engine.strings.append(string)
    canvas = np.full((720, 1280, 3), int(bg), np.uint8)
    out = renderer.draw(canvas, engine, [], {"fps_track": 30.0}, 0.05)
    return renderer, out, string


def test_glow_halo_is_visible_on_dark_mid_and_bright_backgrounds(cfg):
    """R04 §3.5: the halo must be measurable, not just a buffer that exists."""
    for bg in (40, 128, 205):
        renderer, out, string = _glow_scene(cfg, mode=3, strong=True, bg=bg)
        delta = np.abs(out.astype(int) - bg).max(axis=2)
        halo_px = int(((delta > 10) & (delta <= 80)).sum())
        assert halo_px > 600, f"bg={bg}: only {halo_px} halo pixels"
        assert renderer._glow_inner.any() and renderer._glow_outer.any()

        # perpendicular extent at the curve midpoint
        from src.vibration import curve_points

        pts = curve_points(cfg.vibration, string.vibration, string.p0, string.p1, 0.05)
        px = renderer._px(pts[len(pts) // 2])
        column = delta[max(0, px[1] - 26) : px[1] + 27, px[0]]
        assert int((column > 10).sum()) >= 6, f"bg={bg}: halo thinner than 6 px"


def test_glow_strength_toggle_changes_emitted_light(cfg):
    _, strong, _ = _glow_scene(cfg, mode=3, strong=True, bg=128)
    _, weak, _ = _glow_scene(cfg, mode=3, strong=False, bg=128)
    energy_strong = float(np.abs(strong.astype(int) - 128).sum())
    energy_weak = float(np.abs(weak.astype(int) - 128).sum())
    assert energy_strong > energy_weak * 1.15, (energy_strong, energy_weak)


def test_more_lines_cover_more_pixels(cfg):
    """3/5-line modes must actually put more wave line on screen than 1 line."""
    cores = []
    for mode in (1, 3, 5):
        _, out, _ = _glow_scene(cfg, mode=mode, strong=True, bg=205)
        delta = np.abs(out.astype(int) - 205).max(axis=2)
        cores.append(int((delta > 80).sum()))
    assert cores[0] < cores[1] < cores[2], cores


def test_line_mode_keys_switch_the_renderer(cfg, tmp_path, monkeypatch):
    import main as app_module

    class _Cam:
        def read(self):
            return np.zeros((720, 1280, 3), np.uint8)

        def release(self):
            pass

    class _Tracker:
        rejected = 0

        def process(self, canvas, ts):
            return []

        def close(self):
            pass

    cfg.logging.dir = str(tmp_path)
    cfg.audio.enabled = False
    cfg.display.fullscreen = False
    monkeypatch.setattr(app_module, "Camera", lambda _cfg: _Cam())
    monkeypatch.setattr(app_module, "HandTracker", lambda _cfg: _Tracker())
    app = app_module.VirtualStringsApp(cfg, headless=True, audio_enabled=False)
    assert app.renderer.line_mode == cfg.vibration.line_mode
    for key, expected in ((ord("1"), 1), (ord("5"), 5), (ord("3"), 3)):
        app._handle_key(key, 1.0)
        assert app.renderer.line_mode == expected
    strong = app.renderer.strong_glow
    app._handle_key(ord("g"), 2.0)
    assert app.renderer.strong_glow is not strong
    app.camera.release() if hasattr(app.camera, "release") else None
    app.tracker.close()
