#!/usr/bin/env python3
"""Synthetic visual reference frames + render cost, with no camera involved.

Writes deterministic PNGs for the states R02 §4.3 asks to inspect (idle, light
pluck, heavy pluck, decay) and for long/short/diagonal strings, plus a "legacy"
rendering of the same scene using the old single-slow-sine look so the two can be
compared side by side. Also measures per-frame rendering cost for 10 idle and 10
vibrating strings.

Usage:
    python scripts/render_fixtures.py            # write logs/fixtures/*.png
    python scripts/render_fixtures.py --perf     # also print render cost
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.camera import ViewTransform  # noqa: E402
from src.config import load_config  # noqa: E402
from src.palette import ColorPalette  # noqa: E402
from src.renderer import Renderer  # noqa: E402
from src.string_engine import StringEngine, VString  # noqa: E402
from src.vibration import StringVibration, amplitude_px_for_force, excite  # noqa: E402

OUT_SIZE = (1280, 720)
STRINGS = [
    ((0.08, 0.12), (0.92, 0.20)),  # long, near horizontal
    ((0.10, 0.32), (0.55, 0.38)),  # medium
    ((0.62, 0.30), (0.90, 0.46)),
    ((0.15, 0.72), (0.85, 0.62)),  # long diagonal
    ((0.30, 0.20), (0.36, 0.62)),  # short vertical
]


def _scene(cfg, force: float | None, t: float = 0.0):
    engine = StringEngine(cfg)
    palette = ColorPalette(seed=11.0)
    for i, (p0, p1) in enumerate(STRINGS):
        string = VString(
            id=i + 1,
            p0=np.asarray(p0, dtype=float),
            p1=np.asarray(p1, dtype=float),
            color=palette.next_color(),
            created_ts=0.0,
        )
        if force is not None:
            amp = amplitude_px_for_force(force, cfg.vibration) / cfg.vibration.reference_width_px
            string.vibration = excite(cfg.vibration, None, 120.0 + 90.0 * i, amp, t, string.length)
        engine.strings.append(string)
    engine._next_id = len(STRINGS) + 1
    return engine


def _legacy_vibration(cfg, freq: float) -> StringVibration:
    """The pre-R02 look: one slow sine, large amplitude, no fine structure."""
    return StringVibration(
        amplitude=0.030,
        t0=0.0,
        decay=1.4,
        omega=2.0 * np.pi * 1.1,
        phases=(0.0, 0.0, 0.0, 0.0),
        energy=1.0,
        freq_audio=freq,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="render synthetic reference frames")
    parser.add_argument("--perf", action="store_true", help="measure render cost")
    parser.add_argument("--out", default="logs/fixtures")
    args = parser.parse_args(argv)

    cfg = load_config()
    out_dir = cfg.resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    transform = ViewTransform.fit((720, 1280, 3), OUT_SIZE, mirror=True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False

    written = []
    cases = {
        "idle": (None, 0.0),
        "light": (0.15, 0.05),
        "heavy": (1.00, 0.05),
        "decay": (1.00, 0.55),
    }
    for name, (force, t) in cases.items():
        engine = _scene(cfg, force, t=0.0)
        canvas = np.full((OUT_SIZE[1], OUT_SIZE[0], 3), 42, dtype=np.uint8)
        out = renderer.draw(canvas, engine, [], {"fps_track": 30.0}, t)
        path = out_dir / f"r02_{name}.png"
        cv2.imwrite(str(path), out)
        written.append(path)

    # legacy comparison for the same plucked scene
    engine = _scene(cfg, None)
    for i, string in enumerate(engine.strings):
        string.vibration = _legacy_vibration(cfg, 120.0 + 90.0 * i)
    legacy_cfg = replace(cfg)
    canvas = np.full((OUT_SIZE[1], OUT_SIZE[0], 3), 42, dtype=np.uint8)
    out = renderer.draw(canvas, engine, [], {"fps_track": 30.0}, 0.30)
    path = out_dir / "r02_legacy_compare.png"
    cv2.imwrite(str(path), out)
    written.append(path)

    print(f"wrote {len(written)} frames to {out_dir}")
    for path in written:
        print(f"  {path.name}")

    if args.perf:
        _perf(cfg, transform, out_dir)
    return 0


def _perf(cfg, transform, out_dir: Path) -> None:
    renderer = Renderer(cfg, transform)
    blank = np.full((OUT_SIZE[1], OUT_SIZE[0], 3), 42, dtype=np.uint8)

    def measure(engine, frames=20):
        renderer.draw(blank.copy(), engine, [], {"fps_track": 30.0}, 0.0)
        times = []
        for i in range(frames):
            t0 = time.perf_counter()
            renderer.draw(blank.copy(), engine, [], {"fps_track": 30.0}, 0.05 + i * 0.001)
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(times)), float(np.percentile(times, 95))

    results = {}
    renderer.show_hud = False
    results["empty"] = measure(StringEngine(cfg))
    renderer.show_hud = True
    results["hud_only"] = measure(StringEngine(cfg))
    renderer.show_hud = False

    idle = StringEngine(cfg)
    palette = ColorPalette(seed=3.0)
    for i in range(10):
        idle.strings.append(
            VString(
                id=i + 1,
                p0=np.array([0.05 + 0.02 * i, 0.06 + 0.045 * i]),
                p1=np.array([0.95 - 0.02 * i, 0.42 + 0.03 * i]),
                color=palette.next_color(),
                created_ts=0.0,
            )
        )
    results["idle_10"] = measure(idle)

    for string in idle.strings:
        amp = amplitude_px_for_force(1.0, cfg.vibration) / cfg.vibration.reference_width_px
        string.vibration = excite(cfg.vibration, None, 300.0, amp, 0.0, string.length)
    results["live_10"] = measure(idle, frames=12)

    renderer.show_hud = True
    results["live_10_hud"] = measure(idle, frames=12)

    print("\nrender cost (1280x720, uint8 canvas, this machine):")
    for name, (mean, p95) in results.items():
        print(f"  {name:14s} mean {mean:6.2f} ms   p95 {p95:6.2f} ms")
    print(f"  strings per scene: 10 ({'vibrating' if True else ''})")


if __name__ == "__main__":
    raise SystemExit(main())
