"""Karplus-Strong plucked-string synthesis and the non-blocking audio output.

Two layers, deliberately separated so the synthesis can be tested without any
audio device:

* :class:`SynthEngine` — pure numpy. Voices live in a bounded list, the mix is
  soft-limited with ``tanh`` so it cannot clip, and a pluck returns immediately
  (it never renders a whole sound synchronously).
* :class:`AudioOutput` — a ``sounddevice`` ``OutputStream`` whose callback pulls
  ``blocksize`` frames from the engine. If the device cannot be opened the lab
  enters an explicitly labelled **SILENT** diagnostic mode; silent mode is never
  reported as a passing audio check.

Timing bookkeeping records, per voice, the callback timestamp of its first
rendered sample. That is a *proxy* for audible feedback — it stops at the audio
callback, before the speaker, and is labelled as such in the report.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .config import AppConfig


@dataclass
class Voice:
    freq: float
    amp: float
    buf: np.ndarray
    pos: int = 0
    rho: float = 0.995
    started_ts: float = 0.0
    first_render_ts: float | None = None
    frames_rendered: int = 0
    active: bool = True


class SynthEngine:
    """Bounded polyphonic Karplus-Strong engine (no I/O)."""

    def __init__(self, cfg: AppConfig, rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.sr = int(cfg.audio.sample_rate)
        self.rng = rng or np.random.default_rng(1234)
        self._lock = threading.Lock()
        self.voices: list[Voice] = []
        self.muted = False
        self.master = float(cfg.audio.master_volume)
        self.pluck_total = 0
        self.voice_steals = 0
        self.callback_count = 0
        self.peak = 0.0
        self.last_callback_ts: float | None = None
        self.latency_samples: list[float] = []

    # ------------------------------------------------------------------ API
    def pluck(self, freq: float, force: float, now: float | None = None) -> Voice | None:
        """Schedule a pluck. Returns the voice, or ``None`` if audio is disabled."""
        if not self.cfg.audio.enabled:
            return None
        now = time.monotonic() if now is None else now
        f = float(np.clip(freq, 20.0, self.sr / 4.0))
        period = max(2, int(round(self.sr / f)))
        # Excitation: short noise burst, lowpassed so the attack is not harsh.
        noise = self.rng.uniform(-1.0, 1.0, period).astype(np.float32)
        noise[1:] = 0.5 * (noise[1:] + noise[:-1])
        gain = self.cfg.audio.voice_min_gain + (
            self.cfg.audio.voice_max_gain - self.cfg.audio.voice_min_gain
        ) * float(np.clip(force, 0.0, 1.0))
        # rho is the per-period decay that yields -60 dB after t60 seconds.
        t60 = max(0.05, float(self.cfg.audio.t60_s))
        rho = float(0.001 ** (1.0 / max(1.0, f * t60)))
        voice = Voice(
            freq=float(self.sr / period),
            amp=gain,
            buf=noise,  # unit-amplitude excitation; gain is applied on read
            rho=rho,
            started_ts=now,
        )
        with self._lock:
            max_voices = max(1, int(self.cfg.audio.max_voices))
            while len(self.voices) >= max_voices:
                self.voices.pop(0)  # steal the oldest voice
                self.voice_steals += 1
            self.voices.append(voice)
            self.pluck_total += 1
        return voice

    def set_muted(self, muted: bool) -> None:
        self.muted = bool(muted)

    def active_voices(self) -> int:
        with self._lock:
            return len(self.voices)

    def render(self, frames: int, now: float | None = None) -> np.ndarray:
        """Render ``frames`` stereo samples. Called from the audio callback."""
        now = time.monotonic() if now is None else now
        out = np.zeros(frames, dtype=np.float32)
        with self._lock:
            self.callback_count += 1
            self.last_callback_ts = now
            survivors: list[Voice] = []
            for voice in self.voices:
                buf = voice.buf
                n = buf.size
                pos = voice.pos
                amp = voice.amp
                rho = voice.rho
                # One pass over the delay line reads every cell *before* writing
                # it (the loop filter only ever needs the untouched neighbour),
                # so a pass of k <= n samples is exactly equivalent to k scalar
                # steps - and can be done as one vectorised update instead of a
                # per-sample Python loop. This is what keeps the audio callback
                # cheap enough for 24 voices.
                remaining, offset = frames, 0
                while remaining > 0:
                    # Never cover a whole period in one chunk: the scalar
                    # reference updates the delay line in place, so cell n-1
                    # must read the *already updated* cell 0 at the wrap.
                    k = min(remaining, n - pos, n - 1)
                    idx = pos + np.arange(k)
                    nxt = np.where(idx + 1 == n, 0, idx + 1)
                    cur = buf[idx]
                    out[offset : offset + k] += cur * amp
                    buf[idx] = rho * 0.5 * (cur + buf[nxt])
                    pos = 0 if pos + k == n else pos + k
                    offset += k
                    remaining -= k
                voice.pos = pos
                if voice.first_render_ts is None:
                    voice.first_render_ts = now
                    self.latency_samples.append(now - voice.started_ts)
                    if len(self.latency_samples) > 256:
                        self.latency_samples.pop(0)
                voice.frames_rendered += frames
                voice.active = float(np.max(np.abs(buf))) > 1e-4
                if voice.active:
                    survivors.append(voice)
            self.voices = survivors

        if self.muted:
            out[:] = 0.0
        else:
            out *= self.master
            # tanh soft limiting: |out| < 1 always, so the mix cannot clip
            out = np.tanh(out)
            peak = float(np.max(np.abs(out))) if frames else 0.0
            self.peak = max(self.peak * 0.999, peak)
        stereo = np.repeat(out[:, None], self.cfg.audio.channels, axis=1)
        return stereo.astype(np.float32)

    def latency_stats(self) -> dict:
        if not self.latency_samples:
            return {"count": 0, "p50_ms": None, "p95_ms": None}
        arr = np.array(self.latency_samples, dtype=float) * 1000.0
        return {
            "count": len(arr),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }


class AudioOutput:
    """``sounddevice`` output stream; falls back to an explicit SILENT mode."""

    def __init__(self, engine: SynthEngine, cfg: AppConfig):
        self.engine = engine
        self.cfg = cfg
        self.stream = None
        self.mode = "uninitialized"  # "device" | "silent"
        self.error: str | None = None
        self.xruns = 0
        self.start_ts: float | None = None
        self.measured_device_latency_ms: float | None = None

    def start(self) -> bool:
        if not self.cfg.audio.enabled:
            self.mode = "silent"
            self.error = "audio disabled by config"
            return False
        try:
            import sounddevice as sd

            self.stream = sd.OutputStream(
                samplerate=self.cfg.audio.sample_rate,
                blocksize=self.cfg.audio.blocksize,
                channels=self.cfg.audio.channels,
                dtype="float32",
                device=self.cfg.audio.device,
                callback=self._callback,
            )
            self.stream.start()
            self.mode = "device"
            self.start_ts = time.monotonic()
            try:
                self.measured_device_latency_ms = float(self.stream.latency) * 1000.0
            except Exception:
                self.measured_device_latency_ms = None
            return True
        except Exception as exc:  # pragma: no cover - device dependent
            self.error = f"{type(exc).__name__}: {exc}"
            self.stream = None
            if self.cfg.audio.silent_if_unavailable:
                self.mode = "silent"
                return False
            self.mode = "error"
            raise

    def _callback(self, outdata, frames, time_info, status) -> None:  # pragma: no cover
        if status:
            self.xruns += 1
        data = self.engine.render(frames)
        if data.shape != outdata.shape:
            data = data.reshape(outdata.shape)
        outdata[:] = data

    @property
    def device_latency_ms(self) -> float | None:
        """Output latency reported by the backend (None in silent mode)."""
        return self.measured_device_latency_ms

    def stop(self) -> None:
        if self.stream is not None:  # pragma: no cover - device dependent
            try:
                self.stream.stop()
                self.stream.close()
            finally:
                self.stream = None
