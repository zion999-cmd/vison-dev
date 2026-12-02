#!/usr/bin/env python3
"""Where the frame time goes (bottleneck evidence for the report).

Times each stage of the loop separately on live frames: camera read, the
crop/mirror/resize transform, hand inference, tracking+interaction, rendering,
and the RGB conversion handed to the model. Prints mean/p95 per stage.
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.camera import Camera, ViewTransform  # noqa: E402
from src.config import load_config  # noqa: E402
from src.hand_motion import HandMotionTracker  # noqa: E402
from src.hand_tracker import HandTracker  # noqa: E402
from src.renderer import Renderer  # noqa: E402
from src.string_engine import StringEngine  # noqa: E402


def pct(values, q):
    return float(np.percentile(values, q)) if values else 0.0


def main(frames: int = 120) -> int:
    cfg = load_config()
    cam = Camera(cfg.camera)
    frame0 = cam.read()
    if frame0 is None:
        print("no camera frame")
        return 1
    transform = ViewTransform.fit(frame0.shape, (cfg.display.target_width, cfg.display.target_height), cfg.camera.mirror)
    tracker = HandTracker(cfg)
    motion = HandMotionTracker(cfg)
    engine = StringEngine(cfg)
    renderer = Renderer(cfg, transform)

    timings = {k: [] for k in ["read", "transform", "infer", "track", "render", "loop"]}
    t_loop = time.monotonic()
    for i in range(frames + 5):
        t0 = time.monotonic()
        frame = cam.read()
        t1 = time.monotonic()
        canvas = transform.apply(frame)
        t2 = time.monotonic()
        obs = tracker.process(canvas, t0)
        t3 = time.monotonic()
        hands = motion.update(obs, t3, 1 / 30, transform.aspect)
        engine.update(hands, t3, 1 / 30)
        t4 = time.monotonic()
        out = renderer.draw(canvas, engine, hands, {"fps_camera": 30.0}, t3)
        t5 = time.monotonic()
        if i >= 5:  # skip warm-up (model build + first inference)
            timings["read"].append((t1 - t0) * 1000)
            timings["transform"].append((t2 - t1) * 1000)
            timings["infer"].append((t3 - t2) * 1000)
            timings["track"].append((t4 - t3) * 1000)
            timings["render"].append((t5 - t4) * 1000)
    total = time.monotonic() - t_loop
    cam.release()
    tracker.close()

    print(f"frames={frames + 5}  wall={total:.2f}s  loop_fps={(frames + 5) / total:.1f}")
    for key, values in timings.items():
        if not values:
            continue
        print(f"{key:10s} mean {statistics.fmean(values):6.2f} ms   p50 {pct(values, 50):6.2f}   p95 {pct(values, 95):6.2f}")
    print(f"canvas {transform.out_w}x{transform.out_h} from {frame0.shape[1]}x{frame0.shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 120))
