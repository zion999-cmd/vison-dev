#!/usr/bin/env python3
"""Pinch calibration: prompted poses, per-frame logging, candidate comparison.

All on-screen text is English on purpose — OpenCV's Hershey fonts cannot render
CJK, so Chinese prompts would appear as garbage.

Phases are labelled explicitly and kept apart:

    OPEN_HOLD      open hand, held still            (distribution baseline)
    PINCH_HOLD     thumb/index held together        (distribution, jitter)
    TRANSITION     natural open/close cycles         (confirmation latency)
    NEGATIVE_NEAR  fingers close but NOT touching    (false-positive test)
    NEGATIVE_POINT index pointing at the camera      (2D foreshortening test)
    NEGATIVE_SIDE  hand sideways to the camera
    VALIDATION     fresh open/pinch cycles, used ONLY to check the frozen
                   thresholds — never for fitting (no tune-and-validate loop)

The label source is *the prompted pose*, not verified physical contact. That is a
stated limitation: `PINCH_HOLD` means "the person said they were pinching".
Uncertain intervals can be dropped by editing the JSONL before analysis.

Outputs (all local, nothing uploaded, no video):
    logs/pinch_calib_<stamp>.jsonl       per-frame features + landmarks
    logs/pinch_calib_<stamp>_summary.json  counts, quantiles, candidate comparison

Usage:
    python scripts/calibrate_pinch.py            # 2 cycles, ~60 s
    python scripts/calibrate_pinch.py --quick    # one cycle, ~35 s
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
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

WAIT_LIMIT_S = 120.0


@dataclass
class Phase:
    start: float
    duration: float
    label: str
    prompt: str
    kind: str  # "hold" | "transition" | "negative" | "validation"
    use_for_fit: bool = True

    @property
    def end(self) -> float:
        return self.start + self.duration


def build_phases(quick: bool) -> list[Phase]:
    seq = [
        (4.0, "OPEN_HOLD", "OPEN HAND - fingers apart, hold still", "hold"),
        (5.0, "PINCH_HOLD", "PINCH thumb+index until the tips touch - hold", "hold"),
        (3.0, "OPEN_HOLD", "OPEN HAND again - hold still", "hold"),
        (5.0, "PINCH_HOLD", "PINCH again - hold it like a real gesture", "hold"),
    ]
    if not quick:
        seq += [
            (8.0, "TRANSITION", "OPEN and CLOSE your pinch about once per second", "transition"),
            (5.0, "NEGATIVE_NEAR", "FINGERS CLOSE BUT NOT TOUCHING - hold a small gap", "negative"),
            (5.0, "NEGATIVE_POINT", "POINT the index finger AT THE CAMERA", "negative"),
            (5.0, "NEGATIVE_SIDE", "TURN the hand SIDEWAYS (palm to the side)", "negative"),
            (8.0, "VALIDATION", "VALIDATION: open, then pinch, then open again", "validation"),
        ]
    phases: list[Phase] = []
    t = 0.0
    for duration, label, prompt, kind in seq:
        phases.append(Phase(t, duration, label, prompt, kind, use_for_fit=(kind != "validation")))
        t += duration
    return phases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pinch calibration")
    parser.add_argument("--quick", action="store_true", help="one pinch cycle, ~35 s")
    parser.add_argument("--hand", default="L", choices=["L", "R"], help="which hand to use")
    parser.add_argument("--scene", default="default", help="scene identifier recorded in the log")
    parser.add_argument("--space", default=None, choices=["screen2d", "world3d"],
                        help="override gesture.pinch_space for this run")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.space:
        cfg.gesture.pinch_space = args.space
    phases = build_phases(args.quick)
    total = phases[-1].end

    cam = Camera(cfg.camera)
    first = cam.read()
    if first is None:
        print("camera not available")
        return 2
    out_size = (1280, 720)
    transform = ViewTransform.fit(first.shape, out_size, cfg.camera.mirror)
    tracker = HandTracker(cfg)
    motion = HandMotionTracker(cfg)
    engine = StringEngine(cfg)
    renderer = Renderer(cfg, transform)
    renderer.show_hud = False

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = ROOT / "logs" / f"pinch_calib_{stamp}.jsonl"
    summary_path = ROOT / "logs" / f"pinch_calib_{stamp}_summary.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.namedWindow(cfg.display.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(cfg.display.window_name, out_size[0], out_size[1])

    print(f"space={cfg.gesture.pinch_space} hand={args.hand} scene={args.scene}")
    print(f"waiting for a hand (up to {WAIT_LIMIT_S:.0f}s), then {total:.0f}s of prompted poses")
    print(f"log -> {log_path}")

    samples: list[dict] = []
    started = last = time.monotonic()
    armed = False
    streak = 0
    wait_start = started
    t = 0.0

    with log_path.open("w", encoding="utf-8") as fh:
        while True:
            now = time.monotonic()
            frame = cam.read()
            if frame is None:
                continue
            canvas = transform.apply(frame)
            dt = min(0.5, now - last)
            last = now
            obs = tracker.process(canvas, now)
            hands = motion.update(obs, now, dt, transform.aspect)
            engine.update(hands, now, dt)

            if not armed:
                streak = streak + 1 if any(h.observed for h in hands) else 0
                if streak >= 3:
                    armed, started, t = True, now, 0.0
                elif now - wait_start >= WAIT_LIMIT_S:
                    break
            else:
                t = now - started
                if t >= total:
                    break

            phase = next((p for p in phases if p.start <= t < p.end), None) if armed else None
            if phase is not None:
                for hand in hands:
                    if not hand.observed:
                        continue
                    rec = {
                        "ts": round(t, 4),
                        "wall": round(now - started, 4),
                        "label": phase.label,
                        "kind": phase.kind,
                        "hand": hand.hand_id,
                        "handedness_conf": round(float(hand.handedness_score), 4),
                        "valid": bool(hand.measurement_valid),
                        "reason": hand.invalid_reason,
                        "space": hand.pinch_space,
                        "ratio": hand.pinch_ratio,
                        "raw": hand.pinch_raw,
                        "ratio_2d": hand.ratio_2d,
                        "palm_2d": hand.palm_scale,
                        "ratio_3d": hand.ratio_3d,
                        "palm_3d": hand.palm_scale_3d,
                        "thumb_angle": hand.thumb_angle_deg,
                        "index_angle": hand.index_angle_deg,
                        "closing_velocity": hand.closing_velocity,
                        "evidence": hand.evidence,
                        "window": hand.evidence_window,
                        "phase": hand.pinch_phase,
                        "confirmed": bool(hand.pinch_active),
                        "event": hand.pinch_event,
                        "landmarks": None
                        if hand.landmarks is None
                        else [[round(float(x), 5), round(float(y), 5)] for x, y in hand.landmarks],
                        "world": None
                        if getattr(hand, "world_landmarks", None) is None
                        else [[round(float(v), 5) for v in p] for p in hand.world_landmarks],
                    }
                    samples.append(rec)
                    fh.write(json.dumps(rec) + "\n")

            vis = renderer.draw(canvas, engine, hands, {}, now)
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 92), (0, 0, 0), -1)
            if phase is None:
                headline = "RAISE ONE HAND INTO VIEW - the run starts automatically"
                remain = WAIT_LIMIT_S - (now - wait_start)
            else:
                headline = f"[{phase.label}] {phase.prompt}"
                remain = max(0.0, phase.end - t)
            cv2.putText(vis, headline, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(vis, f"{remain:4.1f}s   space={cfg.gesture.pinch_space}   "
                             f"hand={args.hand}", (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (220, 220, 220), 1, cv2.LINE_AA)
            cv2.imshow(cfg.display.window_name, vis)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break
            fh.flush()

    cv2.destroyAllWindows()
    cam.release()
    tracker.close()

    if not samples:
        print("no samples: no hand was tracked during the prompts")
        return 3
    summary = analyse(samples, cfg, args.hand, args.scene, log_path)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary)
    print(f"\nsummary -> {summary_path}")
    return 0


# --------------------------------------------------------------------- stats
def _quantiles(values, name):
    if not values:
        return {name: None}
    arr = np.asarray(values, dtype=float)
    return {
        name: {
            "n": int(arr.size),
            "min": round(float(arr.min()), 4),
            "p05": round(float(np.percentile(arr, 5)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(arr.max()), 4),
            "mad": round(float(np.median(np.abs(arr - np.median(arr)))), 4),
        }
    }


def analyse(samples: list[dict], cfg, hand_id: str, scene: str, log_path: Path) -> dict:
    by_label: dict[str, list[dict]] = {}
    for s in samples:
        by_label.setdefault(s["label"], []).append(s)

    valid = [s for s in samples if s["valid"]]
    reasons: dict[str, int] = {}
    for s in samples:
        reasons[s["reason"]] = reasons.get(s["reason"], 0) + 1

    fit = [s for s in valid if not s["label"].startswith("VALIDATION") and s["kind"] != "validation"]

    def ratios(rows, key):
        return [r[key] for r in rows if r.get(key) is not None]

    pinch_fit = [s for s in fit if s["label"] == "PINCH_HOLD"]
    open_fit = [s for s in fit if s["label"] == "OPEN_HOLD"]
    neg_fit = [s for s in fit if s["kind"] == "negative"]

    summary = {
        "scene": scene,
        "hand": hand_id,
        "space": cfg.gesture.pinch_space,
        "pinch_enter": cfg.gesture.pinch_enter,
        "pinch_exit": cfg.gesture.pinch_exit,
        "samples_total": len(samples),
        "samples_valid": len(valid),
        "coverage": round(len(valid) / max(1, len(samples)), 3),
        "rejections": reasons,
        "per_label_frames": {k: len(v) for k, v in sorted(by_label.items())},
        "selected_ratio": {
            "pinch_hold": _quantiles(ratios(pinch_fit, "raw"), "raw"),
            "open_hold": _quantiles(ratios(open_fit, "raw"), "raw"),
            "negative": _quantiles(ratios(neg_fit, "raw"), "raw"),
        },
        "ratio_2d": {
            "pinch_hold": _quantiles(ratios(pinch_fit, "ratio_2d"), "raw"),
            "open_hold": _quantiles(ratios(open_fit, "ratio_2d"), "raw"),
        },
        "ratio_3d": {
            "pinch_hold": _quantiles(ratios(pinch_fit, "ratio_3d"), "raw"),
            "open_hold": _quantiles(ratios(open_fit, "ratio_3d"), "raw"),
        },
        "within_hold_jitter": _jitter(pinch_fit, open_fit),
        "candidates": {},
        "notes": [],
    }

    for name in ("a_screen2d", "b_world3d", "c_screen2d_velocity"):
        summary["candidates"][name] = _evaluate_candidate(samples, cfg, name)

    # verdict
    enough = len(ratios(pinch_fit, "raw")) >= 60 and len(ratios(open_fit, "raw")) >= 30
    overlap = None
    if pinch_fit and open_fit:
        pinch_p95 = float(np.percentile(ratios(pinch_fit, "raw"), 95))
        open_p05 = float(np.percentile(ratios(open_fit, "raw"), 5))
        overlap = round(pinch_p95 - open_p05, 4)
    if not enough:
        verdict = "INCONCLUSIVE"
        summary["notes"].append(
            f"insufficient samples for a threshold decision "
            f"(pinch={len(ratios(pinch_fit,'raw'))}, open={len(ratios(open_fit,'raw'))}); "
            "keep the configured values provisional"
        )
    elif overlap is not None and overlap >= 0:
        verdict = "INCONCLUSIVE"
        summary["notes"].append(
            f"PINCH_HOLD p95 ({pinch_p95:.3f}) overlaps OPEN_HOLD p05 ({open_p05:.3f}); "
            "the classes are not separable with this feature on this data"
        )
    else:
        verdict = "SEPARABLE"
        summary["notes"].append(
            f"PINCH_HOLD p95 {pinch_p95:.3f} < OPEN_HOLD p05 {open_p05:.3f}: "
            "config thresholds sit inside the gap"
        )
    summary["verdict"] = verdict
    summary["label_source"] = (
        "prompted human pose (NOT independently verified contact); "
        "VALIDATION phases are excluded from fitting"
    )
    summary["log"] = str(log_path)
    return summary


def _jitter(pinch_rows, open_rows) -> dict:
    def mad(rows, key="raw"):
        values = [r[key] for r in rows if r.get(key) is not None]
        if len(values) < 3:
            return None
        arr = np.asarray(values, dtype=float)
        return round(float(np.median(np.abs(arr - np.median(arr)))), 4)

    return {"pinch_hold_mad": mad(pinch_rows), "open_hold_mad": mad(open_rows)}


def _evaluate_candidate(samples: list[dict], cfg, name: str) -> dict:
    """Frozen-rule evaluation on identical samples (no tuning here)."""
    key = "ratio_3d" if name == "b_world3d" else "ratio_2d"
    rows = [s for s in samples if s.get(key) is not None]
    predictable = [s for s in rows if s["kind"] in ("hold", "negative", "validation")]
    tp = fp = fn = tn = 0
    confirm_delays: list[int] = []
    run = 0
    previous = False
    for s in predictable:
        ratio = s[key]
        velocity = s.get("closing_velocity") or 0.0
        decision = ratio < cfg.gesture.pinch_enter
        if name == "c_screen2d_velocity":
            decision = decision and abs(velocity) <= cfg.gesture.closing_velocity_max
        positive_label = s["label"] == "PINCH_HOLD"
        negative_label = s["kind"] in ("negative", "hold") and s["label"] != "PINCH_HOLD"
        if decision and positive_label:
            tp += 1
        elif decision and negative_label:
            fp += 1
        elif (not decision) and positive_label:
            fn += 1
        elif negative_label:
            tn += 1
        if s["kind"] == "transition":
            run = run + 1 if decision and not previous else (0 if not decision else run)
            if decision and not previous:
                run = 1
            if decision and previous and run == 1:
                confirm_delays.append(0)
            previous = decision
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    return {
        "samples": len(rows),
        "coverage_vs_all": round(len(rows) / max(1, len(samples)), 3),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": None if precision is None else round(precision, 3),
        "recall": None if recall is None else round(recall, 3),
        "note": "thresholds frozen at the configured values; this is a check, not a fit",
    }


def print_summary(summary: dict) -> None:
    print("\n=== calibration summary ===")
    print(f"space {summary['space']}  hand {summary['hand']}  scene {summary['scene']}")
    print(f"samples {summary['samples_total']}  valid {summary['samples_valid']}  "
          f"coverage {summary['coverage']:.1%}")
    print(f"rejections: {summary['rejections']}")
    for key in ("selected_ratio", "ratio_2d", "ratio_3d"):
        block = summary[key]
        for label, stats in block.items():
            if not stats:
                continue
            for stat_name, stat in stats.items():
                if stat is None:
                    continue
                print(f"  {key:14s} {label:10s} n={stat['n']:4d} min {stat['min']:.3f} "
                      f"p05 {stat['p05']:.3f} p50 {stat['p50']:.3f} p95 {stat['p95']:.3f} "
                      f"max {stat['max']:.3f} MAD {stat['mad']:.3f}")
    print(f"jitter: {summary['within_hold_jitter']}")
    for name, stats in summary["candidates"].items():
        print(f"  candidate {name:22s} n={stats['samples']:4d} TP {stats['tp']:4d} FP {stats['fp']:3d} "
              f"FN {stats['fn']:3d} TN {stats['tn']:4d} precision {stats['precision']} "
              f"recall {stats['recall']}")
    print(f"VERDICT: {summary['verdict']}")
    for note in summary["notes"]:
        print(f"  - {note}")


if __name__ == "__main__":
    raise SystemExit(main())
