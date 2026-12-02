"""Renderer / transform / config smoke tests (no camera, no audio device)."""

from __future__ import annotations

import numpy as np

from conftest import ASPECT, Rig, add_string, landmarks_for, make_hand
from src.camera import ViewTransform
from src.config import load_config
from src.renderer import Renderer
from src.vibration import curve_points, excite


def test_transform_crops_to_display_aspect_and_mirrors():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :640] = 255  # left half bright
    t = ViewTransform.fit(frame.shape, (1280, 720), mirror=True)
    canvas = t.apply(frame)
    assert canvas.shape == (720, 1280, 3)
    # mirrored: the bright half must now be on the right
    assert canvas[360, 100].mean() < canvas[360, 1180].mean()


def test_transform_cover_crop_keeps_aspect():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    t = ViewTransform.fit(frame.shape, (1000, 1000), mirror=False)
    assert t.crop_w == 480 and t.crop_h == 480
    canvas = t.apply(frame)
    assert canvas.shape == (1000, 1000, 3)


def test_world_pixel_roundtrip(cfg):
    t = ViewTransform.fit((720, 1280, 3), (1600, 900), mirror=True)
    world = np.array([0.25, 0.25 * t.aspect])
    px = t.to_pixels(world)
    back = np.array([px[0] / 1600, px[1] / 1600])
    assert np.allclose(back, world, atol=1e-3)


def test_renderer_draws_strings_and_keeps_endpoints_fixed(cfg):
    t = ViewTransform.fit((720, 1280, 3), (1280, 720), mirror=True)
    rig = Rig(cfg)
    string = add_string(rig.engine, (0.2, 0.5), (0.8, 0.5), cfg)
    string.vibration = excite(
        cfg.vibration, None, 300.0, cfg.vibration.heavy_amplitude_px / cfg.vibration.reference_width_px, 0.0,
        string.length,
    )
    renderer = Renderer(cfg, t)
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    hands = [make_hand("R", index_tip=(0.4, 0.4))]
    out = renderer.draw(canvas, rig.engine, hands, {"fps_camera": 30.0}, 0.05)
    assert out.shape == canvas.shape
    # the drawn curve is displaced in the middle but pinned at both ends
    pts = curve_points(cfg.vibration, string.vibration, string.p0, string.p1, 0.05)
    assert np.allclose(pts[0], string.p0, atol=1e-12)
    assert np.allclose(pts[-1], string.p1, atol=1e-12)
    assert not np.allclose(pts[len(pts) // 2], [0.5, 0.5], atol=1e-9)
    assert int(out.sum()) > 0


def test_renderer_toggles(cfg):
    t = ViewTransform.fit((720, 1280, 3), (640, 360), mirror=True)
    renderer = Renderer(cfg, t)
    renderer.show_hud = False
    renderer.show_skeleton = True
    rig = Rig(cfg)
    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    hands = [make_hand("L", index_tip=(0.5, 0.5))]
    hands[0].landmarks = np.zeros((21, 2))
    out = renderer.draw(canvas, rig.engine, hands, {}, 1.0)
    assert out.shape == canvas.shape


def test_config_loads_all_sections(cfg):
    assert cfg.camera.mirror is True
    assert cfg.gesture.pinch_enter < cfg.gesture.pinch_exit
    assert cfg.strings.freq_min < cfg.strings.freq_max
    assert cfg.strings.golden_angle > 100.0
    assert 0.8 <= cfg.strings.color_saturation <= 1.0
    assert cfg.interaction.max_strings >= 10
    assert cfg.resolve("models/hand_landmarker.task").name == "hand_landmarker.task"


def test_config_defaults_when_file_missing(tmp_path):
    cfg = load_config(tmp_path / "nope.yaml")
    assert cfg.audio.sample_rate == 48000
    assert cfg.tracker.num_hands == 2


def test_all_joints_and_the_pinch_gauge_are_drawn(cfg):
    """Regression for "only the index tip was marked": every joint + the
    thumb<->index gauge must be visible without enabling the skeleton."""
    t = ViewTransform.fit((720, 1280, 3), (1280, 720), mirror=True)
    renderer = Renderer(cfg, t)
    renderer.show_hud = False
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

    pts = landmarks_for((0.5, 0.30), 0.85, 0.10, ASPECT)  # open hand, ratio 0.85
    pts[:, 1] *= ASPECT
    hand = make_hand("R", index_tip=pts[8], landmarks=pts, pinch_active=False)

    out = renderer.draw(canvas, Rig(cfg).engine, [hand], {}, 0.0)
    for idx in (0, 4, 5, 8, 9, 12, 16, 20):
        px = renderer._px(pts[idx])
        assert out[px[1], px[0]].sum() > 0, f"landmark {idx} not drawn"
    gauge = renderer._px(0.25 * pts[4] + 0.75 * pts[8])
    assert out[gauge[1], gauge[0]].sum() > 0, "pinch gauge line not drawn"


def test_pinch_gauge_colour_follows_the_state(cfg):
    t = ViewTransform.fit((720, 1280, 3), (1280, 720), mirror=True)
    renderer = Renderer(cfg, t)
    renderer.show_hud = False
    pts = landmarks_for((0.5, 0.30), 0.25, 0.10, ASPECT)  # 32 px apart: midpoint is clear of the rings
    pts[:, 1] *= ASPECT
    hand = make_hand("R", index_tip=pts[8], landmarks=pts, pinch_active=True)
    hand.pinch_confident = True
    out = renderer.draw(np.zeros((720, 1280, 3), dtype=np.uint8), Rig(cfg).engine, [hand], {}, 0.0)
    px = renderer._px(0.5 * (pts[4] + pts[8]))
    b, g, r = (int(v) for v in out[px[1], px[0]])
    assert g > 150 and r < 120  # green gauge == confidently pinched
