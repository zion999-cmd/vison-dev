#!/usr/bin/env python3
"""LAB-001 Virtual Strings — full-screen AR string instrument.

Run:
    python main.py                # camera + fullscreen window
    python main.py --no-window    # headless timing probe (no GUI, no keyboard)

Controls: F fullscreen, D HUD, H hand skeleton, C clear strings,
          Z undo last string, M mute, ESC quit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from src.audio import AudioOutput, SynthEngine  # noqa: E402
from src.camera import Camera, ViewTransform  # noqa: E402
from src.config import AppConfig, load_config  # noqa: E402
from src.hand_motion import HandMotionTracker  # noqa: E402
from src.hand_tracker import HandTracker  # noqa: E402
from src.renderer import Renderer  # noqa: E402
from src.string_engine import StringEngine  # noqa: E402
from src.telemetry import EventLog  # noqa: E402


class RollingStat:
    def __init__(self, size: int = 120):
        self.values: list[float] = []
        self.size = size

    def add(self, value: float) -> None:
        self.values.append(float(value))
        if len(self.values) > self.size:
            self.values.pop(0)

    @property
    def mean(self) -> float:
        return float(np.mean(self.values)) if self.values else 0.0

    def percentile(self, q: float) -> float:
        return float(np.percentile(self.values, q)) if self.values else 0.0


class VirtualStringsApp:
    def __init__(
        self,
        cfg: AppConfig,
        headless: bool = False,
        audio_enabled: bool = True,
        stress_audio_hz: float = 0.0,
        record_landmarks: str | None = None,
        debug: bool = False,
    ):
        self.cfg = cfg
        self.headless = headless
        # Diagnostic only: fires synthetic plucks so a long soak run actually
        # exercises the audio path. It is never part of normal operation.
        self.stress_audio_hz = stress_audio_hz
        self._next_stress = 0.0
        # opt-in local diagnostic recording of raw landmark samples (no video);
        # it is what scripts/replay_landmarks.py replays, and it stays in logs/.
        self.record_landmarks = record_landmarks
        self._record_fh = None
        self.camera = Camera(cfg.camera)
        frame = self.camera.read()
        if frame is None:
            raise RuntimeError("camera opened but no frame could be read")
        self._first_frame = frame
        self.out_size = (cfg.display.target_width, cfg.display.target_height)
        self.window = None
        if not headless:
            self._init_window()
        self.transform = ViewTransform.fit(frame.shape, self.out_size, cfg.camera.mirror)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        log_dir = cfg.resolve(cfg.logging.dir)
        self.events = EventLog(log_dir / f"events_{stamp}.jsonl", enabled=cfg.logging.events_jsonl)
        self.log_path = self.events.path
        self.metrics_path = log_dir / f"metrics_{stamp}.json"

        self.motion = HandMotionTracker(cfg, self.events.event)
        self.tracker = HandTracker(cfg)
        self.engine = StringEngine(cfg, self.events.event)
        self.synth = SynthEngine(cfg)
        cfg.audio.enabled = cfg.audio.enabled and audio_enabled
        self.audio = AudioOutput(self.synth, cfg)
        self.renderer = Renderer(cfg, self.transform)
        self.renderer.show_debug = debug

        self.fps_camera = RollingStat()
        self.fps_track = RollingStat()
        self.infer_ms = RollingStat()
        self.render_ms = RollingStat()
        self.frame_ms = RollingStat()
        self.frames = 0
        self.dropped_frames = 0
        self._steady_t0: float | None = None
        self._steady_frames0 = 0
        self._reported_steals = 0
        self.quit_requested = False
        self.started = 0.0
        self._last_canvas: np.ndarray | None = None

    # ------------------------------------------------------------------ setup
    def _init_window(self) -> None:
        name = self.cfg.display.window_name
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, self.cfg.display.target_width, self.cfg.display.target_height)
        if self.cfg.display.fullscreen:
            cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self.window = name
        self.out_size = self._query_window_size()

    def _query_window_size(self) -> tuple[int, int]:
        if self.window is None:
            return self.out_size
        try:
            _x, _y, w, h = cv2.getWindowImageRect(self.window)
            if w > 0 and h > 0:
                return int(w), int(h)
        except cv2.error:
            pass
        return self.out_size

    def _toggle_fullscreen(self) -> None:
        if self.window is None:
            return
        self._fullscreen = not getattr(self, "_fullscreen", self.cfg.display.fullscreen)
        prop = cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.window, cv2.WND_PROP_FULLSCREEN, prop)

    def _refresh_transform(self) -> None:
        size = self._query_window_size()
        if size == self.out_size:
            return
        old_aspect = self.transform.aspect
        frame_shape = self._first_frame.shape
        self.out_size = size
        self.transform = ViewTransform.fit(frame_shape, size, self.cfg.camera.mirror)
        self.renderer.transform = self.transform
        self.engine.remap_aspect(old_aspect, self.transform.aspect)
        self.events.event("display/resize", size=list(size), aspect=round(self.transform.aspect, 4))

    # -------------------------------------------------------------------- run
    def run(self, seconds: float | None = None) -> dict:
        ok = self.audio.start()
        if not ok:
            self.events.event("audio/unavailable", mode=self.audio.mode, error=self.audio.error)
        else:
            self.events.event("audio/ready", device=str(self.cfg.audio.device), sr=self.cfg.audio.sample_rate)

        self._fullscreen = self.cfg.display.fullscreen
        self.started = time.monotonic()
        last_t = self.started
        editing_hands: set[str] = set()
        pluck_latencies: list[float] = []

        while not self.quit_requested:
            # checked at the top so a dead camera cannot hang a timed run
            if seconds is not None and (time.monotonic() - self.started) >= seconds:
                self.quit_requested = True
                break
            t_frame = time.monotonic()
            frame = self.camera.read()
            if frame is None:
                self.dropped_frames += 1
                time.sleep(0.005)
                continue
            self._first_frame = frame
            if len(self.engine.strings) == 0 and self.frames == 0:
                self.events.event("camera/ready", shape=list(frame.shape), out=list(self.out_size))

            canvas = self.transform.apply(frame)
            t_infer = time.monotonic()
            observations = self.tracker.process(canvas, t_frame)
            infer_ms = (time.monotonic() - t_infer) * 1000.0

            dt = t_frame - last_t
            last_t = t_frame
            dt = min(dt, 0.5)

            hands = self.motion.update(
                observations, t_frame, dt, self.transform.aspect, editing_hands=editing_hands
            )
            result = self.engine.update(hands, t_frame, dt)
            editing_hands = result.editing_hands

            for event in result.events:
                self.events.event(event.kind, string_id=event.string_id, hands=list(event.hands), **event.detail)

            if self.stress_audio_hz > 0.0 and t_frame >= self._next_stress:
                self._next_stress = t_frame + 1.0 / self.stress_audio_hz
                freq = float(np.random.choice([110.0, 146.83, 220.0, 293.66, 440.0, 587.33]))
                self.synth.pluck(freq, 0.6, now=time.monotonic())
                self.events.event("stress/pluck", freq=freq)

            for pluck in result.plucks:
                voice = self.synth.pluck(pluck.freq, pluck.force, now=time.monotonic())
                self.events.event(
                    "pluck",
                    hand=pluck.hand_id,
                    string_id=pluck.string_id,
                    freq=round(pluck.freq, 2),
                    length=round(pluck.length, 4),
                    speed=round(pluck.speed, 3),
                    force=round(pluck.force, 3),
                    point=[round(float(c), 4) for c in pluck.point],
                    lat_proxy_ms=round((time.monotonic() - pluck.ts) * 1000.0, 3),
                )
                if voice is not None:
                    pluck_latencies.append((time.monotonic() - pluck.ts) * 1000.0)

            stats = {
                "fps_camera": self.fps_camera.mean,
                "fps_track": self.fps_track.mean,
                "infer_ms": self.infer_ms.mean,
                "frame_ms": self.frame_ms.mean,
                "voices": self.synth.active_voices(),
                "voice_steals": self.synth.voice_steals,
                "audio_mode": self.audio.mode.upper(),
                "interaction": result.interaction_state,
                "lost": self.motion.lost_events,
                "identity": self.motion.identity_events,
            }
            t_render = time.monotonic()
            stats["render_ms"] = self.render_ms.mean
            canvas = self.renderer.draw(canvas, self.engine, hands, stats, t_frame)
            self.render_ms.add((time.monotonic() - t_render) * 1000.0)
            self._last_canvas = canvas

            if self.record_landmarks:
                self._record_frame(t_frame, observations)

            if self.synth.voice_steals > self._reported_steals:
                self.events.event(
                    "audio/voice_steal",
                    total=self.synth.voice_steals,
                    delta=self.synth.voice_steals - self._reported_steals,
                    max_voices=self.cfg.audio.max_voices,
                )
                self._reported_steals = self.synth.voice_steals

            self.frames += 1
            now = time.monotonic()
            if self.frames == 11:  # skip model warm-up / first-frame cost
                self._steady_t0 = now
                self._steady_frames0 = self.frames
            # clamp to 1 kHz: a rare scheduler/window-manager stall can hand us
            # a sub-millisecond dt, which must not pollute the rolling mean
            self.fps_camera.add(1.0 / max(1e-3, dt))
            self.fps_track.add(1.0 / max(1e-6, now - t_frame))
            self.infer_ms.add(infer_ms)
            self.frame_ms.add((now - t_frame) * 1000.0)

            if not self.headless:
                cv2.imshow(self.window, canvas)
                key = cv2.waitKey(1) & 0xFF
                self._handle_key(key, t_frame)
                if self.frames % 30 == 0:
                    self._refresh_transform()
            self.events.flush()

        return self._shutdown(pluck_latencies)

    def _record_frame(self, ts: float, observations) -> None:
        if self._record_fh is None:
            path = Path(self.record_landmarks)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._record_fh = path.open("w", encoding="utf-8")
            self.events.event("landmarks/recording", path=str(path))
        record = {
            "ts": round(ts - self.started, 5),
            "hands": [
                {
                    "label": obs.label,
                    "handedness_conf": round(float(obs.score), 4),
                    "landmarks": [[round(float(x), 5), round(float(y), 5)] for x, y in obs.landmarks_norm],
                    "world": None
                    if obs.world_landmarks is None
                    else [[round(float(v), 5) for v in p] for p in obs.world_landmarks],
                }
                for obs in observations
            ],
        }
        self._record_fh.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------------- keys
    def _handle_key(self, key: int, ts: float) -> None:
        if key == 255:
            return
        if key == 27:  # ESC
            self.quit_requested = True
        elif key in (ord("f"), ord("F")):
            self._toggle_fullscreen()
        elif key in (ord("1"), ord("3"), ord("5")):
            self.renderer.line_mode = int(chr(key))
            self.events.event("render/line_mode", mode=self.renderer.line_mode)
        elif key in (ord("g"), ord("G")):
            self.renderer.strong_glow = not self.renderer.strong_glow
            self.events.event("render/glow", strong=self.renderer.strong_glow)
        elif key in (ord("d"), ord("D")):
            # R02 §6 supersedes LAB-001 §8: D is the *debug* overlay (numeric
            # labels, raw/filtered ratios, space, validity, state). The HUD stays
            # on because it carries the FPS/latency evidence.
            self.renderer.show_debug = not self.renderer.show_debug
        elif key in (ord("h"), ord("H")):
            self.renderer.show_skeleton = not self.renderer.show_skeleton
        elif key in (ord("c"), ord("C")):
            for event in self.engine.clear_all(ts):
                self.events.event(event.kind, string_id=event.string_id, hands=list(event.hands), **event.detail)
        elif key in (ord("z"), ord("Z")):
            for event in self.engine.undo_last(ts):
                self.events.event(event.kind, string_id=event.string_id, hands=list(event.hands), **event.detail)
        elif key in (ord("m"), ord("M")):
            self.synth.set_muted(not self.synth.muted)
            self.events.event("audio/mute", muted=self.synth.muted)

    # --------------------------------------------------------------- teardown
    def _shutdown(self, pluck_latencies: list[float]) -> dict:
        duration = time.monotonic() - self.started
        self.audio.stop()
        self.tracker.close()
        self.camera.release()
        if self.window is not None:
            cv2.destroyAllWindows()

        steady_fps = None
        if self._steady_t0 is not None:
            span = time.monotonic() - self._steady_t0
            if span > 0:
                steady_fps = round((self.frames - self._steady_frames0) / span, 2)
        lat = np.array(pluck_latencies, dtype=float) if pluck_latencies else None
        metrics = {
            "duration_s": round(duration, 2),
            "fps_steady": steady_fps,
            "plucks_to_audio_enqueue_ms": None
            if lat is None
            else {
                "count": int(lat.size),
                "p50_ms": round(float(np.percentile(lat, 50)), 3),
                "p95_ms": round(float(np.percentile(lat, 95)), 3),
            },
            "frames": self.frames,
            "dropped_frames": self.dropped_frames,
            "fps_avg": round(self.frames / duration, 2) if duration > 0 else 0.0,
            "fps_recent_mean": round(self.fps_camera.mean, 2),
            "track_fps_recent_mean": round(self.fps_track.mean, 2),
            "infer_ms_mean": round(self.infer_ms.mean, 2),
            "infer_ms_p95": round(self.infer_ms.percentile(95), 2),
            "render_ms_mean": round(self.render_ms.mean, 2),
            "render_ms_p95": round(self.render_ms.percentile(95), 2),
            "frame_ms_mean": round(self.frame_ms.mean, 2),
            "frame_ms_p95": round(self.frame_ms.percentile(95), 2),
            "strings_created": self.engine.create_count,
            "creates_cancelled": self.engine.cancel_count,
            "plucks": self.engine.pluck_count,
            "strings_alive": len(self.engine.strings),
            "lost_events": self.motion.lost_events,
            "recovered_events": self.motion.recovered_events,
            "identity_events": self.motion.identity_events,
            "audio_mode": self.audio.mode,
            "audio_error": self.audio.error,
            "audio_xruns": self.audio.xruns,
            "audio_voice_steals": self.synth.voice_steals,
            "audio_peak": round(float(self.synth.peak), 4),
            "synth_latency_proxy": self.synth.latency_stats(),
            "device_latency_ms": None
            if self.audio.device_latency_ms is None
            else round(self.audio.device_latency_ms, 2),
            "tracker_rejected_low_score": self.tracker.rejected,
            "event_log": str(self.log_path),
        }
        if self._record_fh is not None:
            self._record_fh.close()
            self._record_fh = None
        self.events.event("session/end", **{k: v for k, v in metrics.items() if k != "event_log"})
        self.events.close()
        out = self.cfg.resolve(self.cfg.logging.dir)
        out.mkdir(parents=True, exist_ok=True)
        if self._last_canvas is not None:
            snap = out / (self.metrics_path.stem.replace("metrics_", "snapshot_") + ".png")
            cv2.imwrite(str(snap), self._last_canvas)
            metrics["snapshot"] = str(snap)
        metrics["metrics_path"] = str(self.metrics_path)
        with self.metrics_path.open("w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LAB-001 Virtual Strings")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--no-window", action="store_true", help="headless timing probe")
    parser.add_argument("--seconds", type=float, default=None, help="run for N seconds then exit")
    parser.add_argument("--no-audio", action="store_true", help="disable audio output")
    parser.add_argument("--json-out", default=None, help="write metrics JSON here as well")
    parser.add_argument(
        "--record-landmarks",
        default=None,
        help="diagnostic: write raw landmark samples to this JSONL (local only)",
    )
    parser.add_argument("--debug", action="store_true", help="start with the debug overlay")
    parser.add_argument(
        "--stress-audio",
        type=float,
        default=0.0,
        help="diagnostic: fire synthetic plucks at this rate (Hz) to soak-test audio",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    try:
        app = VirtualStringsApp(
            cfg,
            headless=args.no_window,
            audio_enabled=not args.no_audio,
            stress_audio_hz=args.stress_audio,
            record_landmarks=args.record_landmarks,
            debug=args.debug,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[LAB-001] startup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    metrics = app.run(seconds=args.seconds)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
