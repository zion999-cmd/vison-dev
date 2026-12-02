#!/usr/bin/env python3
"""Fit the pinch thresholds from real hand measurements.

`pinch_ratio = dist(thumb_tip, index_tip) / dist(wrist, middle_mcp)`. The default
thresholds were chosen from anatomy, not from this machine's camera — this
script records what the ratio actually does while a person opens and pinches, so
the enter/exit thresholds can be set from data instead of guesswork.

Run it, follow the on-screen prompts (~30 s), and read the summary:

    python scripts/calibrate_pinch.py

Everything is logged to ``logs/pinch_calib_<stamp>.jsonl`` (one line per frame
per hand). Nothing is uploaded and no video is written.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.camera import Camera, ViewTransform  # noqa: E402
from src.config import load_config  # noqa: E402
from src.hand_motion import HandMotionTracker  # noqa: E402
from src.hand_tracker import HandTracker  # noqa: E402
from src.renderer import Renderer  # noqa: E402
from src.string_engine import StringEngine  # noqa: E402

# (start_s, end_s, label, on-screen prompt)
PHASES = [
    (0.0, 4.0, "prepare", "抓住画面里的手，马上开始"),
    (4.0, 10.0, "open", "张开五指（捏合比值的开放基线）"),
    (10.0, 28.0, "pinch", "反复 4 次：捏合拇指+食指（指尖真正相触）→ 完全松开"),
    (28.0, 34.0, "open", "再次张开五指（确认基线稳定）"),
]
WAIT_LIMIT_S = 120.0  # the timeline only starts once a hand is actually visible


def main() -> int:
    cfg = load_config()
    cam = Camera(cfg.camera)
    frame = cam.read()
    if frame is None:
        print("camera not available")
        return 2

    out_size = (1280, 720)
    transform = ViewTransform.fit(frame.shape, out_size, cfg.camera.mirror)
    tracker = HandTracker(cfg)
    motion = HandMotionTracker(cfg)
    engine = StringEngine(cfg)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = ROOT / "logs" / f"pinch_calib_{stamp}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.namedWindow(cfg.display.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(cfg.display.window_name, out_size[0], out_size[1])

    samples: list[dict] = []
    started = time.monotonic()
    last = started
    total = PHASES[-1][1]
    t = 0.0
    armed = False
    visible_streak = 0
    wait_started = started
    print(f"waiting for a hand ({WAIT_LIMIT_S:.0f}s limit), then {total:.0f}s of prompts")
    print(f"samples -> {log_path}")

    with log_path.open("w", encoding="utf-8") as fh:
        while True:
            wall = time.monotonic()
            fps_frame = cam.read()
            if fps_frame is None:
                continue
            canvas = transform.apply(fps_frame)
            now = time.monotonic()
            dt = min(0.5, now - last)
            last = now
            obs = tracker.process(canvas, now)
            hands = motion.update(obs, now, dt, transform.aspect)
            engine.update(hands, now, dt)

            # The clock only starts once a hand is actually in frame, so the run
            # can be launched unattended and still be useful.
            if not armed:
                visible_streak = visible_streak + 1 if any(h.observed for h in hands) else 0
                if visible_streak >= 3:
                    armed = True
                    started = now
                    t = 0.0
                elif now - wait_started >= WAIT_LIMIT_S:
                    break
            else:
                t = now - started
                if t >= total:
                    break

            phase = next((p for p in PHASES if p[0] <= t < p[1]), PHASES[0]) if armed else None
            for hand in hands:
                if not hand.observed:
                    continue
                if phase is None:
                    continue
                rec = {
                    "t": round(t, 3),
                    "phase": phase[2],
                    "hand": hand.hand_id,
                    "ratio": round(float(hand.pinch_ratio), 4),   # median-filtered signal
                    "raw": round(float(motion.tracks[hand.hand_id].pinch.raw_ratio), 4),
                    "ratio3d": round(float(motion.tracks[hand.hand_id].pinch_ratio_3d), 4),
                    "palm3d": round(float(motion.tracks[hand.hand_id].palm_scale_3d), 4),
                    "pinch": bool(hand.pinch_active),
                    "palm": round(float(motion.tracks[hand.hand_id].palm_scale), 4),
                    "valid": bool(hand.valid),
                }
                samples.append(rec)
                fh.write(json.dumps(rec) + "\n")

            vis = renderer.draw(canvas, engine, hands, {}, now)
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 84), (0, 0, 0), -1)
            if phase is None:
                headline = "请把手举到镜头前并保持 —— 检测到后自动开始"
                remain = WAIT_LIMIT_S - (now - wait_started)
            else:
                headline = f"[{phase[2]}] {phase[3]}"
                remain = max(0.0, phase[1] - t)
            cv2.putText(vis, headline, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, f"{remain:4.1f}s   ratio={hands[0].pinch_ratio if hands else 0:.2f}", (16, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2, cv2.LINE_AA)
            cv2.imshow(cfg.display.window_name, vis)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break
            fh.flush()

    cv2.destroyAllWindows()
    cam.release()
    tracker.close()

    if not samples:
        print("no hand was seen — nothing to calibrate")
        return 3
    return _summary(samples, cfg, log_path)


def _summary(samples: list[dict], cfg, log_path: Path) -> int:
    open_r = np.array([s["ratio"] for s in samples if s["phase"] == "open"], dtype=float)
    pinch_r = np.array([s["ratio"] for s in samples if s["phase"] == "pinch"], dtype=float)
    open_raw = np.array([s.get("raw", s["ratio"]) for s in samples if s["phase"] == "open"], dtype=float)
    pinch_raw = np.array([s.get("raw", s["ratio"]) for s in samples if s["phase"] == "pinch"], dtype=float)
    if pinch_r.size == 0:
        print("no pinch-phase samples: the hand was not tracked while pinching")
        return 3

    def pct(arr, q):
        return float(np.percentile(arr, q)) if arr.size else float("nan")

    print("\n=== measured pinch ratio (dist(thumb,index)/dist(wrist,middle_mcp)) ===")
    print(f"pinch phase n={pinch_r.size:5d}  min {pinch_r.min():.3f}  p05 {pct(pinch_r,5):.3f}  "
          f"p10 {pct(pinch_r,10):.3f}  p20 {pct(pinch_r,20):.3f}  p50 {pct(pinch_r,50):.3f}  "
          f"p90 {pct(pinch_r,90):.3f}  max {pinch_r.max():.3f}")
    if open_r.size:
        print(f"open  phase n={open_r.size:5d}  min {open_r.min():.3f}  p05 {pct(open_r,5):.3f}  "
              f"p10 {pct(open_r,10):.3f}  p50 {pct(open_r,50):.3f}  p90 {pct(open_r,90):.3f}")

    r3d_pinch = np.array([s.get("ratio3d", np.nan) for s in samples if s["phase"] == "pinch"], dtype=float)
    r3d_open = np.array([s.get("ratio3d", np.nan) for s in samples if s["phase"] == "open"], dtype=float)
    r3d_pinch = r3d_pinch[np.isfinite(r3d_pinch)]
    r3d_open = r3d_open[np.isfinite(r3d_open)]
    if r3d_pinch.size:
        print(f"\nworld3d ratio: pinch n={r3d_pinch.size} min {r3d_pinch.min():.3f} "
              f"p10 {pct(r3d_pinch,10):.3f} p50 {pct(r3d_pinch,50):.3f} p90 {pct(r3d_pinch,90):.3f}"
              + (f"  | open p10 {pct(r3d_open,10):.3f}" if r3d_open.size else ""))
        print("  (compare the spread of the two spaces: the tighter one is the better signal)")

    if pinch_raw.size:
        print(f"  raw (unfiltered): pinch min {pinch_raw.min():.3f} p50 {pct(pinch_raw,50):.3f} "
              f"| open p10 {pct(open_raw,10) if open_raw.size else float('nan'):.3f}")
        band = pct(pinch_raw, 50)
        print(f"  raw jitter inside the pinch phase: "
              f"IQR {pct(pinch_raw,75) - pct(pinch_raw,25):.3f} "
              f"(this is why the decision uses the median)")

    touching = pct(pinch_r, 5)
    apart = pct(open_r, 10) if open_r.size else float("nan")
    enter = float(np.clip(touching * 1.8, 0.08, 0.25))
    release = float(np.clip(enter * 1.9, enter + 0.06, min(0.45, apart * 0.9) if np.isfinite(apart) else 0.35))
    print(
        f"\nsuggested: pinch_enter={enter:.2f}  pinch_exit={release:.2f}   "
        f"(current config: {cfg.gesture.pinch_enter:.2f} / {cfg.gesture.pinch_exit:.2f})"
    )
    print(f"separation when open (p10): {apart:.3f} -> exit must stay well below that")
    print(f"samples: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
