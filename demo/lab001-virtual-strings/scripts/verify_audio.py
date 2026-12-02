#!/usr/bin/env python3
"""Real audio-device check for LAB-001.

Opens the actual output stream, plays a short arpeggio through the real
Karplus-Strong engine, and reports measured peak, xruns, callback count and the
pluck-to-first-rendered-sample latency proxy. This exercises the *device* path;
it does not (and cannot) prove that a human heard the sound.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.audio import AudioOutput, SynthEngine  # noqa: E402
from src.config import load_config  # noqa: E402


def main() -> int:
    cfg = load_config()
    synth = SynthEngine(cfg)
    output = AudioOutput(synth, cfg)
    started = output.start()
    print(f"audio mode: {output.mode}  error: {output.error}")
    if not started:
        print("RESULT: SILENT (no output device) — audio verification NOT performed")
        return 1
    print(f"sample rate {cfg.audio.sample_rate}  blocksize {cfg.audio.blocksize}  "
          f"device latency {output.device_latency_ms:.1f} ms")

    # A major arpeggio, one note every 120 ms, well under max_voices.
    for i, freq in enumerate([220.0, 277.18, 329.63, 440.0, 554.37, 659.25]):
        synth.pluck(freq, 0.9, now=time.monotonic())
        time.sleep(0.12)
    time.sleep(1.5)  # let the voices decay

    stats = synth.latency_stats()
    print(f"callbacks {synth.callback_count}  xruns {output.xruns}  "
          f"peak {synth.peak:.4f}  active {synth.active_voices()}")
    print(f"pluck->first-render proxy: p50 {stats['p50_ms']} ms  p95 {stats['p95_ms']} ms "
          f"(n={stats['count']})")
    output.stop()
    ok = output.xruns == 0 and stats["count"] > 0 and synth.peak > 0.0 and synth.peak <= 1.0
    print("RESULT:", "OK" if ok else "CHECK FAILED")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
