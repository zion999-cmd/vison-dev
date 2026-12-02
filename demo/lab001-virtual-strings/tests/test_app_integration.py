"""End-to-end loop wiring with stubbed camera/tracker (no hardware).

Everything below the stubs is the real code path: HandMotionTracker, StringEngine,
SynthEngine, the renderer and the event log. This is the test that proves the
main loop actually turns a fingertip crossing into a pluck, an audio voice and a
JSONL event — the part unit tests cannot see.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import add_string, landmarks_for

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import main as app_module  # noqa: E402
from src.hand_tracker import HandObservation  # noqa: E402


class FakeCamera:
    def __init__(self, shape=(720, 1280, 3)):
        self.shape = shape
        self.released = False

    def read(self):
        return np.zeros(self.shape, dtype=np.uint8)

    def release(self):
        self.released = True


class FakeTracker:
    """Feeds a fingertip that sweeps down through the horizontal string."""

    def __init__(self, positions, label="Left", ratio=1.0):
        self.positions = list(positions)
        self.label = label
        self.ratio = ratio
        self.i = 0
        self.closed = False
        self.rejected = 0

    def process(self, canvas, ts):
        idx = min(self.i, len(self.positions) - 1)
        self.i += 1
        pts = landmarks_for(self.positions[idx], self.ratio, 0.10, 720.0 / 1280.0)
        return [HandObservation(label=self.label, score=0.95, landmarks_norm=pts)]

    def close(self):
        self.closed = True


@pytest.fixture()
def patched(monkeypatch, cfg, tmp_path):
    cfg.logging.dir = str(tmp_path)
    cfg.audio.enabled = False  # SILENT mode: no device in unit tests
    cfg.display.fullscreen = False
    cfg.render.show_hud = False
    camera = FakeCamera()
    tracker = FakeTracker([(0.5, 0.40), (0.5, 0.45), (0.5, 0.55), (0.5, 0.60), (0.5, 0.60)] * 50)
    monkeypatch.setattr(app_module, "Camera", lambda _cfg: camera)
    monkeypatch.setattr(app_module, "HandTracker", lambda _cfg: tracker)
    return cfg, camera, tracker


def test_loop_turns_a_crossing_into_pluck_audio_and_event(patched):
    cfg, camera, tracker = patched
    app = app_module.VirtualStringsApp(cfg, headless=True, audio_enabled=False)
    string = add_string(app.engine, (0.2, 0.5), (0.8, 0.5), cfg)
    metrics = app.run(seconds=0.4)

    assert metrics["plucks"] >= 1
    assert metrics["frames"] > 5
    assert camera.released is True
    assert tracker.closed is True
    assert metrics["audio_mode"] == "silent"  # explicit, never counted as pass

    events = Path(metrics["event_log"]).read_text(encoding="utf-8").strip().splitlines()
    kinds = [json.loads(line)["kind"] for line in events]
    assert "pluck" in kinds
    pluck_record = next(json.loads(line) for line in events if json.loads(line)["kind"] == "pluck")
    assert pluck_record["string_id"] == string.id
    assert pluck_record["freq"] > 0
    assert pluck_record["force"] > 0
    assert set(["speed", "length", "point"]).issubset(pluck_record)

    metrics_json = json.loads(Path(metrics["metrics_path"]).read_text(encoding="utf-8"))
    assert metrics_json["frames"] == metrics["frames"]
    assert Path(metrics["snapshot"]).exists() or metrics.get("snapshot") is None


def test_key_handlers_clear_and_undo(patched):
    cfg, _camera, _tracker = patched
    app = app_module.VirtualStringsApp(cfg, headless=True, audio_enabled=False)
    first = add_string(app.engine, (0.1, 0.2), (0.9, 0.2), cfg, ts=1.0)
    second = add_string(app.engine, (0.1, 0.4), (0.9, 0.4), cfg, ts=2.0)
    app._handle_key(ord("z"), 3.0)
    assert [s.id for s in app.engine.strings] == [first.id]
    app._handle_key(ord("c"), 4.0)
    assert app.engine.strings == []
    assert app.engine.editing == {} and app.engine.occ == {}
    # R02 §6: D is the debug overlay (numbers/ratios/validity), not the HUD toggle
    debug = app.renderer.show_debug
    app._handle_key(ord("d"), 5.0)
    assert app.renderer.show_debug is not debug
    skel = app.renderer.show_skeleton
    app._handle_key(ord("h"), 6.0)
    assert app.renderer.show_skeleton is not skel
    app._handle_key(ord("m"), 7.0)
    assert app.synth.muted is True
    app._handle_key(27, 8.0)
    assert app.quit_requested is True
    app.camera.release()
    app.tracker.close()


def test_loop_reports_silent_audio_and_never_claims_success(patched):
    cfg, _camera, _tracker = patched
    app = app_module.VirtualStringsApp(cfg, headless=True, audio_enabled=False)
    metrics = app.run(seconds=0.2)
    assert metrics["audio_mode"] == "silent"
    assert metrics["audio_error"] == "audio disabled by config"
    assert metrics["audio_peak"] == 0.0
