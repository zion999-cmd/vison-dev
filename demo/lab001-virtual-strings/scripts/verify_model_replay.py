#!/usr/bin/env python3
"""End-to-end check with the real model and a replayed hand photograph.

Synthetic landmarks can prove the *logic*; they cannot prove that the real
Landmarker output actually drives it. This script closes that gap as far as is
possible without a live person:

1. a real hand photograph is composited onto a blank canvas,
2. the photo is swept across a pre-seeded string, one frame at a time,
3. the real pipeline runs on every frame: HandTracker -> HandMotionTracker ->
   StringEngine -> SynthEngine,
4. the resulting plucks (frequency / speed / force) are reported and an
   annotated image per few frames is written to ``logs/``.

It is honestly *not* a live-person test: the hand is a still picture being
translated, so there is no real pinch, no occlusion and no realistic motion
blur. It does validate the model-output -> velocity -> crossing -> sound path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.audio import SynthEngine  # noqa: E402
from src.config import load_config  # noqa: E402
from src.hand_motion import HandMotionTracker  # noqa: E402
from src.hand_tracker import HandTracker  # noqa: E402
from src.string_engine import VString, StringEngine  # noqa: E402

CANVAS = (1280, 720)
ASPECT = CANVAS[1] / CANVAS[0]
DT = 1.0 / 30.0


def place(canvas: np.ndarray, photo: np.ndarray, cx: int, cy: int) -> np.ndarray:
    out = canvas.copy()
    h, w = photo.shape[:2]
    x0, y0 = cx - w // 2, cy - h // 2
    x1, y1 = x0 + w, y0 + h
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(canvas.shape[1], x1), min(canvas.shape[0], y1)
    if sx1 <= sx0 or sy1 <= sy0:
        return out
    out[sy0:sy1, sx0:sx1] = photo[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    mirror = "--mirror" in argv
    record_path = None
    if "--record" in argv:
        record_path = Path(argv[argv.index("--record") + 1])
    cfg = load_config()
    photo = cv2.imread(str(ROOT / "assets" / "right_hand_palm.png"), cv2.IMREAD_COLOR)
    if photo is None:
        print("missing assets/right_hand_palm.png (see scripts/fetch_model.py notes)")
        return 1
    scale = 300.0 / photo.shape[0]
    photo = cv2.resize(photo, (int(photo.shape[1] * scale), int(photo.shape[0] * scale)))
    photo_m = cv2.flip(photo, 1) if mirror else photo
    print(f"input mirrored: {mirror}")

    tracker = HandTracker(cfg)
    motion = HandMotionTracker(cfg)
    engine = StringEngine(cfg)
    synth = SynthEngine(cfg)
    cfg.audio.enabled = True

    # Pre-seed one horizontal string across the middle of the canvas.
    # NOTE: world y = 0.28 with world units = pixel/width, i.e. y takes 0..0.5625
    # on a 1280x720 canvas, so this sits at ~50% of the screen height.
    STRING_Y = 0.28
    engine.strings.append(
        VString(id=1, p0=np.array([0.25, STRING_Y]), p1=np.array([0.75, STRING_Y]),
                color=engine._pick_color(), created_ts=0.0)
    )
    engine._next_id = 2
    print(f"seeded string: 0.25..0.75 at y={STRING_Y}  (f = {engine.strings[0].frequency(cfg):.1f} Hz)")

    blank = np.zeros((CANVAS[1], CANVAS[0], 3), dtype=np.uint8)
    ts = 0.0
    plucks = []
    record_fh = None
    if record_path is not None:
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_fh = record_path.open("w", encoding="utf-8")
        print(f"recording landmark samples -> {record_path}")
    detected = 0
    frames = 0

    # Sweep the photograph from above the string to below it, staying on screen.
    for i in range(-3, 32):
        cy = int(140 + i * 18)
        canvas = place(blank, photo_m, CANVAS[0] // 2, cy)
        ts += DT
        frames += 1
        obs = tracker.process(canvas, ts)
        if record_fh is not None:
            record_fh.write(
                json.dumps(
                    {
                        "ts": round(ts, 5),
                        "hands": [
                            {
                                "label": o.label,
                                "handedness_conf": round(float(o.score), 4),
                                "landmarks": [[round(float(x), 5), round(float(y), 5)]
                                              for x, y in o.landmarks_norm],
                                "world": None
                                if o.world_landmarks is None
                                else [[round(float(v), 5) for v in row] for row in o.world_landmarks],
                            }
                            for o in obs
                        ],
                    }
                )
                + "\n"
            )
        if obs:
            detected += 1
        hands = motion.update(obs, ts, DT, ASPECT, editing_hands=engine.active_edits)
        result = engine.update(hands, ts, DT)
        for pluck in result.plucks:
            voice = synth.pluck(pluck.freq, pluck.force, now=ts)
            plucks.append(pluck)
            print(
                f"  PLUCK frame={i} hand={pluck.hand_id} f={pluck.freq:7.1f} Hz "
                f"speed={pluck.speed:5.2f} u/s force={pluck.force:4.2f} "
                f"u={pluck.u:4.2f} point=({pluck.point[0]:.3f},{pluck.point[1]:.3f}) "
                f"voice={'yes' if voice is not None else 'none'}"
            )
        if i % 6 == 0:
            vis = canvas.copy()
            for hand in hands:
                if hand.index_tip is not None and hand.landmarks is not None:
                    px = (int(hand.index_tip[0] * CANVAS[0]), int(hand.index_tip[1] * CANVAS[0]))
                    cv2.circle(vis, px, 8, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.putText(vis, f"{hand.hand_id} {hand.state.value}", (px[0] + 12, px[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.line(vis, (int(0.25 * CANVAS[0]), int(STRING_Y * CANVAS[0])),
                     (int(0.75 * CANVAS[0]), int(STRING_Y * CANVAS[0])), engine.strings[0].color, 2)
            cv2.putText(vis, f"frame {i}  detected={bool(obs)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(ROOT / "logs" / f"replay_{i:03d}.png"), vis)

    if record_fh is not None:
        record_fh.close()
    tracker.close()
    stats = synth.latency_stats()
    seen = sorted({h.hand_id for h in hands if h.observed})
    print(
        f"\nframes={frames} frames_with_hand={detected} ({100.0 * detected / frames:.0f}%) "
        f"plucks={len(plucks)} hand_slots_last_frame={seen} voices_created={synth.pluck_total}"
    )
    if plucks:
        freqs = [p.freq for p in plucks]
        print(f"  freq range {min(freqs):.1f}..{max(freqs):.1f} Hz, "
              f"force {min(p.force for p in plucks):.2f}..{max(p.force for p in plucks):.2f}")
        print(f"  synth: voices still active {synth.active_voices()}, latency proxy {stats}")
    print("RESULT:", "OK (real model drove a real pluck)" if plucks else "NO PLUCK")
    return 0 if plucks else 4


if __name__ == "__main__":
    raise SystemExit(main())
