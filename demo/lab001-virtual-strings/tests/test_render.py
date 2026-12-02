"""Renderer / transform / config smoke tests (no camera, no audio device)."""

from __future__ import annotations

import numpy as np

from conftest import Rig, add_string, make_hand
from src.camera import ViewTransform
from src.config import load_config
from src.renderer import Renderer
from src.vibration import excite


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
    string.vibration = excite(None, cfg.vibration.max_amplitude, 300.0, 0.0, cfg.vibration)
    renderer = Renderer(cfg, t)
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    hands = [make_hand("R", index_tip=(0.4, 0.4))]
    out = renderer.draw(canvas, rig.engine, hands, {"fps_camera": 30.0}, 0.05)
    assert out.shape == canvas.shape
    # the drawn curve is displaced in the middle but pinned at both ends
    pts = renderer._curve_points(string, 0.05)
    assert np.allclose(pts[0], string.p0, atol=1e-9)
    assert np.allclose(pts[-1], string.p1, atol=1e-9)
    assert not np.allclose(pts[len(pts) // 2], [0.5, 0.5], atol=1e-9)
    assert out.sum() > 0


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
    assert len(cfg.strings.palette) >= 6
    assert cfg.interaction.max_strings >= 10
    assert isinstance(cfg.strings.palette[0], tuple)
    assert cfg.resolve("models/hand_landmarker.task").name == "hand_landmarker.task"


def test_config_defaults_when_file_missing(tmp_path):
    cfg = load_config(tmp_path / "nope.yaml")
    assert cfg.audio.sample_rate == 48000
    assert cfg.tracker.num_hands == 2
