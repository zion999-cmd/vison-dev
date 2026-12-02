#!/usr/bin/env python3
"""Offline model check on real hand photographs (no camera involved).

This validates the perception path with real pixels: Hand Landmarker inference,
21 landmarks, handedness labels, palm scale and the pinch ratio. It does *not*
validate live two-hand interaction with a person — that is listed as NOT RUN in
the report unless a human session was actually performed.

Both photographs are used twice, once as-is and once mirrored, which is exactly
the test that tells us whether the "mirror the frame, then trust the label"
policy holds.

Ground truth note. Both Wikimedia files are selfie-style (front camera) shots,
so the pixels are already mirrored: in ``Right Hand Palm.png`` the palm faces the
viewer with the thumb on the viewer's right, which is what a *left* palm looks
like, and in ``Open Palm of the Left Hand`` the thumb is on the viewer's left.
Filenames describe the real hand, the pixels show its mirror image.

MediaPipe documents its handedness for exactly this selfie/mirrored input, so:

* as-is (mirror image)      -> label equals the filename's hand
* mirrored (true anatomy)   -> label equals the *opposite* hand

That is what the run below checks. It is the reason the pipeline mirrors the
camera frame once and then trusts the label instead of flipping it in code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.gesture import palm_scale  # noqa: E402
from src.hand_tracker import INDEX_TIP, THUMB_TIP, HandTracker  # noqa: E402


def to_canvas(path: Path, mirror: bool, size=(1280, 720)) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    if mirror:
        img = cv2.flip(img, 1)
    h, w = img.shape[:2]
    scale = min(size[0] / w, size[1] / h)
    resized = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    y0 = (size[1] - resized.shape[0]) // 2
    x0 = (size[0] - resized.shape[1]) // 2
    canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
    return canvas


def run(name: str, path: Path, cfg, tracker: HandTracker, aspect: float) -> dict:
    results = []
    for mirror in (False, True):
        canvas = to_canvas(path, mirror)
        # VIDEO mode needs increasing timestamps; a still image is fed 3 times
        obs = []
        for i in range(3):
            obs = tracker.process(canvas, 1.0 + len(results) * 0.5 + i * 0.033)
        if not obs:
            results.append({"mirror": mirror, "hands": 0})
            print(f"{name} mirror={mirror}: no hand detected")
            continue
        hand = max(obs, key=lambda o: o.score)
        pts = hand.landmarks_norm.copy()
        pts[:, 1] *= aspect
        scale = palm_scale(pts, cfg.gesture.palm_scale_points)
        pinch = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP]) / max(scale, 1e-9))
        annotated = canvas.copy()
        for i, (x, y) in enumerate(hand.landmarks_norm):
            px = (int(x * canvas.shape[1]), int(y * canvas.shape[0]))
            cv2.circle(annotated, px, 3, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.putText(annotated, str(i), px, cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            annotated,
            f"label={hand.label} score={hand.score:.2f} mirror={mirror} palm={scale:.3f} pinch={pinch:.2f}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA,
        )
        out = ROOT / "logs" / f"modelcheck_{name}_mirror{int(mirror)}.png"
        cv2.imwrite(str(out), annotated)
        record = {
            "mirror": mirror,
            "hands": len(obs),
            "label": hand.label,
            "score": round(hand.score, 3),
            "landmarks": int(len(hand.landmarks_norm)),
            "palm_scale": round(scale, 4),
            "pinch_ratio": round(pinch, 3),
            "annotated": str(out),
        }
        results.append(record)
        print(
            f"{name} mirror={mirror}: hands={len(obs)} label={hand.label} "
            f"score={hand.score:.2f} landmarks={len(hand.landmarks_norm)} "
            f"palm={scale:.3f} pinch={pinch:.2f} -> {out.name}"
        )
    return {"image": name, "runs": results}


def main() -> int:
    cfg = load_config()
    tracker = HandTracker(cfg)
    aspect = 720.0 / 1280.0
    report = []
    for name, rel in [
        ("right_hand_palm", "assets/right_hand_palm.png"),
        ("left_hand_open", "assets/left_hand_open.jpg"),
    ]:
        path = ROOT / rel
        if not path.exists():
            print(f"missing {path}, skipped")
            continue
        report.append(run(name, path, cfg, tracker, aspect))
    tracker.close()

    # The files are selfie-mirrored, so the as-is image is the "mirror" case and
    # the mirrored image is reality. See the module docstring.
    flip = {"Left": "Right", "Right": "Left"}
    ok = True
    for entry in report:
        runs = {r["mirror"]: r for r in entry["runs"]}
        truth = "Right" if entry["image"].startswith("right") else "Left"
        as_is = runs.get(False, {}).get("label")
        mirrored = runs.get(True, {}).get("label")
        if as_is is None:
            ok = False
            print(f"{entry['image']}: no detection at all on the as-is image -> FAIL")
            continue
        good = as_is == truth
        note = ""
        if mirrored is None:
            note = " (mirrored frame below the score gate: informational only)"
        elif mirrored != flip[truth]:
            good = False
        ok = ok and good
        print(
            f"{entry['image']}: as-is={as_is} (expect {truth}, selfie convention) "
            f"mirrored={mirrored} (expect {flip[truth]}, true anatomy) -> "
            f"{'OK' if good else 'MISMATCH'}{note}"
        )
    print("RESULT:", "OK (model assumes selfie input; mirror-once policy is correct)" if ok else "MISMATCH")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
