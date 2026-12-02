#!/usr/bin/env python3
"""Generate the R04 preview artifacts through the **production** renderer.

Nothing here re-implements drawing: every pixel comes from
``src.renderer.Renderer.draw`` (``srcc.renderer`` is the same object the running
demo uses), so what a reviewer sees is what the app shows.

Outputs (committed, they are small and contain no user imagery):

    previews/single_line_preview.png    1 line, camera-like background
    previews/triple_line_preview.png    3 lines (default)
    previews/five_line_preview.png      5 lines
    previews/line_modes_compare.png     1/3/5 stacked, labelled
    previews/backgrounds_compare.png    dark / camera-like / bright, 3 lines
    previews/decay_sequence.png         heavy pluck -> decay -> rest
    previews/line_modes.gif             animated 1/3/5 side by side

Backgrounds are synthetic: a uniform dark tone, a uniform bright tone, and a
"camera-like" gradient with soft blobs and sensor noise. A real camera frame was
deliberately NOT used (no user imagery is committed).

Usage:
    python scripts/render_previews.py            # write previews/ + perf numbers
    python scripts/render_previews.py --no-gif   # PNGs only (faster)
"""

from __future__ import annotations

import argparse
import sys
import time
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
from src.vibration import amplitude_px_for_force, excite

SIZE = (1280, 720)
FPS_REF = 30.0
#: hero string plus context strings (world units, screen-width normalised)
SCENE = [
    ((0.08, 0.16), (0.92, 0.22)),
    ((0.10, 0.42), (0.46, 0.48)),
    ((0.58, 0.38), (0.92, 0.52)),
    ((0.16, 0.74), (0.84, 0.62)),
]


def background(kind: str) -> np.ndarray:
    if kind == "dark":
        return np.full((SIZE[1], SIZE[0], 3), 38, np.uint8)
    if kind == "bright":
        return np.full((SIZE[1], SIZE[0], 3), 200, np.uint8)
    # camera-like: gradient + soft blobs + sensor noise
    y, x = np.mgrid[0 : SIZE[1], 0 : SIZE[0]]
    base = 70 + 40 * (x / SIZE[0]) + 25 * np.sin(y / 90.0)
    img = np.dstack([base, base * 0.95, base * 0.85]).astype(np.int16)
    for cx, cy, r, val in ((260, 180, 150, 60), (900, 300, 220, 40), (500, 640, 260, 35)):
        mask = ((x - cx) ** 2 + (y - cy) ** 2) < r * r
        img[mask] += val
    rng = np.random.default_rng(3)
    img += rng.integers(-6, 7, img.shape)
    # smooth the sensor noise: keeps the "camera" feel but lets PNG compress
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 1.1)


def scene(cfg, force: float | None, t0: float = 0.0, seed: int = 11) -> StringEngine:
    engine = StringEngine(cfg)
    palette = ColorPalette(seed=seed)
    for i, (p0, p1) in enumerate(SCENE):
        string = VString(
            id=i + 1,
            p0=np.asarray(p0, dtype=float),
            p1=np.asarray(p1, dtype=float),
            color=palette.next_color(),
            created_ts=0.0,
        )
        if force is not None:
            amp = amplitude_px_for_force(force, cfg.vibration) / cfg.vibration.reference_width_px
            string.vibration = excite(cfg.vibration, None, 120.0 + 80.0 * i, amp, t0, string.length)
        engine.strings.append(string)
    engine._next_id = len(SCENE) + 1
    return engine


def render(cfg, bg_kind: str, mode: int, force: float | None, t: float, t0: float = 0.0) -> np.ndarray:
    transform = ViewTransform.fit((SIZE[1], SIZE[0], 3), SIZE, True)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False
    renderer.line_mode = mode
    engine = scene(cfg, force, t0=t0)
    return renderer.draw(background(bg_kind), engine, [], {"fps_track": FPS_REF}, t)


SAVE_SCALE = 0.8  # 1280x720 -> 1024x576 keeps the committed previews small


def save(path: Path, img: np.ndarray) -> None:
    if SAVE_SCALE != 1.0:
        img = cv2.resize(img, None, fx=SAVE_SCALE, fy=SAVE_SCALE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (len(text) * 15 + 26, 40), (0, 0, 0), -1)
    cv2.putText(out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def crop(img: np.ndarray, y0: int = 60, y1: int = 620) -> np.ndarray:
    return img[y0:y1, 40:1240]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="render R04 preview artifacts")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--out", default="previews")
    args = parser.parse_args(argv)

    cfg = load_config()
    out_dir = cfg.resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- single / triple / five, camera-like background --------------------
    for mode, name in ((1, "single_line_preview.png"), (3, "triple_line_preview.png"), (5, "five_line_preview.png")):
        img = render(cfg, "camera", mode, 1.0, 0.06)
        save(out_dir / name, img)
        print(f"  {name}")

    # --- 1/3/5 comparison ------------------------------------------------
    rows = []
    for mode in (1, 3, 5):
        rows.append(label(crop(render(cfg, "camera", mode, 1.0, 0.06)), f"{mode}-line mode"))
    save(out_dir / "line_modes_compare.png", np.vstack(rows))
    print("  line_modes_compare.png")

    # --- background visibility (dark / camera-like / bright) --------------
    rows = []
    for kind in ("dark", "camera", "bright"):
        rows.append(label(crop(render(cfg, kind, 3, 1.0, 0.06)), f"{kind} background (3-line)"))
    save(out_dir / "backgrounds_compare.png", np.vstack(rows))
    print("  backgrounds_compare.png")

    # --- decay sequence ---------------------------------------------------
    shots = []
    for t in (0.05, 0.35, 0.75, 1.4):
        img = render(cfg, "camera", 3, 1.0, t, t0=0.0)
        shots.append(label(crop(img), f"t = {t:.2f}s after a hard pluck"))
    save(out_dir / "decay_sequence.png", np.vstack(shots))
    print("  decay_sequence.png")

    # --- animated preview (GIF, 1/3/5 side by side) -----------------------
    if not args.no_gif:
        try:
            from PIL import Image
        except ImportError:  # pragma: no cover
            print("  (Pillow missing: skipping the GIF)")
        else:
            frames = []
            n_frames, step = 20, 0.08
            for i in range(n_frames):
                t = 0.03 + i * step
                panels = []
                for mode in (1, 3, 5):
                    img = render(cfg, "dark", mode, 1.0, t)
                    panels.append(label(crop(img, 60, 500), f"{mode}-line"))
                strip = np.hstack(panels)
                small = cv2.resize(strip, (960, 360), interpolation=cv2.INTER_AREA)
                frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).convert("P", palette=Image.ADAPTIVE, colors=128))
            gif_path = out_dir / "line_modes.gif"
            frames[0].save(
                gif_path, save_all=True, append_images=frames[1:], duration=int(step * 1000),
                loop=0, optimize=True,
            )
            print(f"  line_modes.gif  ({gif_path.stat().st_size / 1024:.0f} kB)")

    perf(cfg)
    print(f"\npreviews -> {out_dir}")
    return 0


def load() -> float:
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        import os

        return float(os.getloadavg()[0])


def perf(cfg) -> None:
    """Render cost for 1/3/5 lines with 1 and 10 strings (same machine, now)."""
    transform = ViewTransform.fit((SIZE[1], SIZE[0], 3), SIZE, True)
    blank = np.full((SIZE[1], SIZE[0], 3), 60, np.uint8)

    def build(n: int, live: bool) -> StringEngine:
        """Exactly n strings (long, crossing the screen) so the numbers are honest."""
        engine = StringEngine(cfg)
        palette = ColorPalette(seed=5.0)
        for i in range(n):
            string = VString(
                id=i + 1,
                p0=np.array([0.06 + 0.01 * i, 0.06 + 0.03 * i]),
                p1=np.array([0.94 - 0.01 * i, 0.40 + 0.02 * i]),
                color=palette.next_color(),
                created_ts=0.0,
            )
            if live:
                amp = amplitude_px_for_force(1.0, cfg.vibration) / cfg.vibration.reference_width_px
                string.vibration = excite(cfg.vibration, None, 200.0, amp, 0.0, string.length)
            engine.strings.append(string)
        return engine

    def measure(engine, mode, frames=12) -> tuple[float, float]:
        renderer = Renderer(cfg, transform)
        renderer.line_mode = mode
        renderer.draw(blank.copy(), engine, [], {"fps_track": FPS_REF}, 0.0)
        times = []
        for i in range(frames):
            t0 = time.perf_counter()
            renderer.draw(blank.copy(), engine, [], {"fps_track": FPS_REF}, 0.05 + i * 0.001)
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(times)), float(np.percentile(times, 95))

    print("\nrender cost (1280x720 + HUD, this machine, current load):")
    print(f"  (1 string = full-screen diagonal; load avg {load():.2f})")
    print("  mode  strings  mean_ms   p95_ms")
    for n, live in ((1, True), (10, True), (10, False)):
        for mode in (1, 3, 5):
            mean, p95 = measure(build(n, live), mode)
            tag = "vibrating" if live else "idle"
            print(f"  {mode:4d}  {n:2d} {tag:9s} {mean:7.2f}  {p95:7.2f}")


if __name__ == "__main__":
    raise SystemExit(main())
