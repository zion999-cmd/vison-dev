"""Damped visual vibration of a plucked string.

``offset(u, t) = A * exp(-decay * (t - t0)) * sin(pi * u) * cos(omega * (t - t0))``

``sin(pi*u)`` is zero at ``u=0`` and ``u=1``, so the two endpoints never move,
whatever the amplitude: the animation cannot change the geometry, and collision
detection keeps using the *static* baseline segment.

The visual angular frequency is derived from the audio frequency only through a
clamped divisor (2.5-8 Hz), i.e. it is decoupled on purpose: a 1200 Hz string
must not alias against a ~30 FPS display.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .collision import map_range
from .config import VibrationConfig


@dataclass
class Vibration:
    amplitude: float
    decay: float
    omega: float
    t0: float

    def offset(self, u: float, t: float) -> float:
        if u <= 0.0 or u >= 1.0:
            return 0.0  # endpoints are pinned exactly: np.sin(pi) is not exactly 0
        tau = max(0.0, t - self.t0)
        return self.amplitude * np.exp(-self.decay * tau) * np.sin(np.pi * u) * np.cos(self.omega * tau)

    def current_amplitude(self, t: float) -> float:
        return self.amplitude * float(np.exp(-self.decay * max(0.0, t - self.t0)))

    def alive(self, t: float, epsilon: float) -> bool:
        return self.current_amplitude(t) >= epsilon


def visual_omega(freq: float, cfg: VibrationConfig) -> float:
    f_vis = float(np.clip(freq / cfg.freq_divisor, cfg.freq_vis_min, cfg.freq_vis_max))
    return 2.0 * np.pi * f_vis


def amplitude_for_force(force: float, cfg: VibrationConfig) -> float:
    return cfg.min_amplitude + (cfg.max_amplitude - cfg.min_amplitude) * map_range(force, 0.0, 1.0)


def excite(previous: Vibration | None, amplitude: float, freq: float, t: float, cfg: VibrationConfig) -> Vibration:
    """Re-excite a string. Repeated plucks restart the envelope at the new amplitude."""
    omega = visual_omega(freq, cfg)
    if previous is not None and previous.alive(t, cfg.epsilon):
        # keep continuity of motion but adopt the louder / newer excitation
        amplitude = max(amplitude, previous.current_amplitude(t))
    return Vibration(amplitude=amplitude, decay=cfg.decay, omega=omega, t0=t)
