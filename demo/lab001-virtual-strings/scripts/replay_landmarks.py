#!/usr/bin/env python3
"""Replay timestamped landmark samples through the *production* gesture logic.

No camera and no audio: this feeds :class:`HandMotionTracker` and
:class:`StringEngine` exactly the observations the tracker would produce, in
timestamp order, so the pinch state machine, phases, pending intents and string
creation/pluck decisions can be inspected deterministically.

Two inputs:

* ``--recording logs/landmarks_*.jsonl`` — written by
  ``python main.py --record-landmarks ...`` (local only, never committed).
* ``--synthetic`` — a deterministic, labelled scenario (open → closing → held
  pinch → opening → open, plus a "near but not touching" and a "finger pointing
  at the camera" negative). Same input for every candidate → A/B comparison.

Usage:
    python scripts/replay_landmarks.py --synthetic
    python scripts/replay_landmarks.py --synthetic --space world3d
    python scripts/replay_landmarks.py --recording logs/landmarks_20261202_*.jsonl --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.hand_motion import HandMotionTracker  # noqa: E402
from src.hand_tracker import HandObservation  # noqa: E402
from src.string_engine import StringEngine  # noqa: E402

DT = 1.0 / 30.0
ASPECT = 720.0 / 1280.0


# ------------------------------------------------------------------ synthetic
def _landmarks(ratio_2d: float, palm: float = 0.10) -> np.ndarray:
    """Canvas-normalised 21 landmarks with a controllable 2-D pinch ratio."""
    pts = np.zeros((21, 2))
    pts[0] = (0.5, 0.55)
    pts[9] = (0.5, 0.55 - palm)
    pts[8] = (0.5, 0.55 - palm * 1.25)
    pts[4] = pts[8] + np.array([-ratio_2d * palm, 0.0])
    pts[5] = pts[9] + np.array([-0.02, 0.0])
    pts[12] = (0.5, 0.55 - palm * 1.35)
    pts[16] = (0.5, 0.55 - palm * 1.3)
    pts[20] = (0.5, 0.55 - palm * 1.1)
    pts[:, 1] /= ASPECT  # world -> canvas normalised
    return pts


def _world(ratio_3d: float, palm_3d: float = 0.090) -> np.ndarray:
    pts = np.zeros((21, 3))
    pts[0] = (0.0, 0.0, 0.0)
    pts[9] = (0.0, palm_3d, 0.0)
    pts[8] = (0.0, palm_3d * 1.2, 0.0)
    pts[4] = (ratio_3d * palm_3d, palm_3d * 1.2, 0.0)
    return pts


def synthetic_scenario(space: str = "screen2d", seed: int = 7):
    """Yield (label, ts, ratio_2d, ratio_3d) — the same input for every candidate."""
    rng = np.random.default_rng(seed)
    script: list[tuple[str, str, float, float]] = []  # (label, kind, ratio2d, ratio3d)
    for _ in range(20):
        script.append(("OPEN_HOLD", "hold", 1.00, 1.02))
    for i in range(6):  # closing
        t = i / 5.0
        script.append(("TRANSITION", "transition", 0.90 - 0.82 * t, 0.95 - 0.85 * t))
    for i in range(45):  # held pinch with realistic jitter
        jitter = float(rng.normal(0.0, 0.05))
        spike = 0.55 if i in (9, 23, 31) else 0.0  # one-frame landmark glitches
        script.append(("PINCH_HOLD", "hold", 0.12 + jitter + spike, 0.13 + jitter))
    for i in range(8):  # opening
        t = i / 7.0
        script.append(("TRANSITION", "transition", 0.15 + 0.85 * t, 0.16 + 0.86 * t))
    for _ in range(20):
        script.append(("OPEN_HOLD", "hold", 1.00, 1.02))
    for _ in range(40):  # near but not touching: visually a gap
        script.append(("NEGATIVE_NEAR", "negative", 0.42, 0.45))
    # fast transient: the ratio collapses for 2 frames while the hand sweeps past
    script.append(("NEGATIVE_SWEEP", "negative", 0.90, 0.95))
    script.append(("NEGATIVE_SWEEP", "negative", 0.10, 0.12))
    script.append(("NEGATIVE_SWEEP", "negative", 0.10, 0.12))
    script.append(("NEGATIVE_SWEEP", "negative", 0.90, 0.95))
    for _ in range(10):
        script.append(("OPEN_HOLD", "hold", 1.00, 1.02))
    for _ in range(30):  # pointing at the camera: 2-D collapses, 3-D does not
        script.append(("NEGATIVE_POINT", "negative", 0.11, 0.62))
    for _ in range(10):
        script.append(("TRANSITION", "transition", 0.9, 0.95))
    for _ in range(5):  # validation cycles (not used for fitting)
        script.append(("VALIDATION", "validation", 0.12, 0.13))
    for _ in range(10):
        script.append(("VALIDATION", "validation", 1.00, 1.02))

    ts = 0.0
    for label, kind, r2d, r3d in script:
        ts += DT
        yield label, kind, ts, r2d, r3d


# ------------------------------------------------------------------- playback
def run_replay(records, cfg, source: str) -> dict:
    motion = HandMotionTracker(cfg)
    engine = StringEngine(cfg)
    reasons: dict[str, int] = {}
    labels: list[dict] = []
    events: list[dict] = []
    samples = valid = 0

    for label, kind, ts, r2d, r3d in records:
        pts = _landmarks(r2d)
        world = _world(r3d) if cfg.gesture.pinch_space == "world3d" else _world(r3d)
        obs = [HandObservation(label="Left", score=0.95, landmarks_norm=pts, world_landmarks=world)]
        hands = motion.update(obs, ts, DT, ASPECT)
        result = engine.update(hands, ts, DT)
        samples += 1
        hand = hands[0]
        if hand.measurement_valid:
            valid += 1
        reasons[hand.invalid_reason] = reasons.get(hand.invalid_reason, 0) + 1
        labels.append(
            {
                "ts": round(float(ts), 4),
                "label": label,
                "kind": kind,
                "ratio_2d": None if hand.ratio_2d is None else round(hand.ratio_2d, 4),
                "ratio_3d": None if hand.ratio_3d is None else round(hand.ratio_3d, 4),
                "phase": hand.pinch_phase,
                "confirmed": bool(hand.pinch_active),
                "event": hand.pinch_event,
                "valid": bool(hand.measurement_valid),
                "reason": hand.invalid_reason,
                "evidence": hand.evidence,
                "closing_velocity": hand.closing_velocity,
            }
        )
        for event in result.events:
            events.append({"ts": round(float(ts), 4), "kind": event.kind, "hands": list(event.hands)})
        if hand.pinch_event:
            events.append({"ts": round(float(ts), 4), "kind": f"pinch/{hand.pinch_event}"})

    if source == "synthetic":
        metrics = _score_synthetic(labels)
        metrics["gated"] = _score_synthetic(labels, velocity_gate=cfg.gesture.closing_velocity_max)
    else:
        metrics = {}
    return {
        "source": source,
        "space": cfg.gesture.pinch_space,
        "samples": samples,
        "valid": valid,
        "coverage": round(valid / max(1, samples), 3),
        "rejection_reasons": reasons,
        "events": events,
        "pinch_events": [e for e in events if e["kind"].startswith("pinch/")],
        "strings_created": engine.create_count,
        "plucks": engine.pluck_count,
        "metrics": metrics,
        "timeline_samples": labels[:5] + labels[-5:],
    }


def _score_synthetic(labels: list[dict], velocity_gate: float | None = None) -> dict:
    """Score the production timeline; an optional offline gate models candidate C.

    ``velocity_gate`` only ever *removes* confirmations (|closing velocity| must
    stay below the gate), i.e. it is "candidate A plus a transient filter" and
    never invents a confirmation the production rule did not make.
    """
    tp = fp = fn = tn = 0
    latency: list[int] = []
    run = 0
    for row in labels:
        confirmed = row["confirmed"]
        if velocity_gate is not None and confirmed:
            velocity = row.get("closing_velocity")
            if velocity is not None and abs(velocity) > velocity_gate:
                confirmed = False
        if row["label"] == "PINCH_HOLD":
            if confirmed:
                tp += 1
            else:
                fn += 1
        elif row["kind"] in ("hold", "negative"):
            if confirmed:
                fp += 1
            else:
                tn += 1
        if row["kind"] == "transition":
            if confirmed:
                run += 1
            else:
                if run:
                    latency.append(run)
                run = 0
    if run:
        latency.append(run)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": None if tp + fp == 0 else round(tp / (tp + fp), 3),
        "recall": None if tp + fn == 0 else round(tp / (tp + fn), 3),
        "confirm_transition_samples": latency,
        "confirm_latency_ms": [round(n * DT * 1000.0, 1) for n in latency],
    }


def load_recording(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        hand = rec["hands"][0] if rec["hands"] else None
        yield (
            rec.get("label", "UNLABELLED"),
            rec.get("kind", "hold"),
            float(rec["ts"]),
            hand,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="replay landmark samples")
    parser.add_argument("--synthetic", action="store_true", help="deterministic labelled scenario")
    parser.add_argument("--recording", default=None, help="JSONL written by --record-landmarks")
    parser.add_argument("--space", default=None, choices=["screen2d", "world3d"])
    parser.add_argument("--json", default=None, help="write the summary JSON here")
    parser.add_argument("--seed-string", type=float, default=None, metavar="Y",
                        help="seed one horizontal string at this world y (string units)")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.space:
        cfg.gesture.pinch_space = args.space

    if args.recording:
        raw = []
        for label, kind, ts, obs in load_recording(Path(args.recording)):
            if obs is None:
                continue
            pts = np.asarray(obs["landmarks"], dtype=float)
            world = None if obs.get("world") is None else np.asarray(obs["world"], dtype=float)
            raw.append((label, kind, ts, pts, world))
        # feed recorded samples directly
        motion = HandMotionTracker(cfg)
        engine = StringEngine(cfg)
        if args.seed_string is not None:
            from src.string_engine import VString

            engine.strings.append(
                VString(
                    id=engine._next_id,
                    p0=np.array([0.25, args.seed_string]),
                    p1=np.array([0.75, args.seed_string]),
                    color=engine._pick_color(),
                    created_ts=0.0,
                )
            )
            engine._next_id += 1
        reasons: dict[str, int] = {}
        valid = samples = 0
        events = []
        for label, kind, ts, pts, world in raw:
            obs = [HandObservation(label="Left", score=0.95, landmarks_norm=pts, world_landmarks=world)]
            hands = motion.update(obs, ts, DT, ASPECT)
            engine.update(hands, ts, DT)
            samples += 1
            valid += int(hands[0].measurement_valid)
            reasons[hands[0].invalid_reason] = reasons.get(hands[0].invalid_reason, 0) + 1
            if hands[0].pinch_event:
                events.append({"ts": round(float(ts), 4), "kind": f"pinch/{hands[0].pinch_event}"})
        summary = {
            "source": str(args.recording),
            "space": cfg.gesture.pinch_space,
            "samples": samples,
            "valid": valid,
            "coverage": round(valid / max(1, samples), 3),
            "rejection_reasons": reasons,
            "pinch_events": events,
            "strings_created": engine.create_count,
            "plucks": engine.pluck_count,
        }
    else:
        if not args.synthetic:
            parser.error("choose --synthetic or --recording PATH")
        records = ((label, kind, ts, r2d, r3d) for label, kind, ts, r2d, r3d in synthetic_scenario())
        summary = run_replay(records, cfg, "synthetic")

    print(json.dumps(summary, indent=2))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
