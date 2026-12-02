"""Oscilloscope-style damped string vibration (R02 §4).

The previous build displaced the string with a single slow sine and ended up
looking like a rope swinging. R02 asks for a thin luminous string that develops a
dense, ECG/oscilloscope-like waveform, wide in the middle and pinned at both
ends, with afterimage trails.

Geometry
--------
For endpoints p0, p1, rest line ``p(u) = p0 + u*(p1-p0)`` and unit normal ``n``:

    d(u, t) = A(t) * sin(pi*u) * S(u, t)
    S(u, t) = [ w0*cos(w*t + f0) + sum_k wk*sin(2*pi*k*u + rk*w*t + fk) ] / norm
    A(t)   = A0 * exp(-decay * (t - t0))

* ``sin(pi*u)`` is exactly 0 at u=0 and u=1, so *every* layer of the drawing is
  pinned to the endpoints; the envelope (not the instantaneous curve) peaks in
  the middle.
* ``S`` is normalised by ``w0 + sum(wk)`` so ``|S| <= 1``: oscillation is bounded,
  the fundamental dominates and the harmonics only add fine structure.
* ``rk`` keeps the temporal harmonics band-limited (they run slower than the
  fundamental), so a 10 Hz fundamental never aliases.
* The displacement is always along ``n`` — i.e. perpendicular to the string —
  so any orientation works; there is no fixed screen-vertical motion.

Phase continuity
----------------
Repeated plucks must not jump the phase. Each excitation stores the phase it
inherits at ``t0`` from the previous oscillation, so ``d(u,t)`` is continuous in
time across retriggers even when the pitch (hence omega) changes.

Visible rate is decoupled from audio: the audio frequency is compressed by
``freq_divisor`` into 3-10 Hz and capped below ``fps_cap_ratio`` of the
presentation rate. The "fast vibration" impression comes from spatial fine
structure plus time-offset trails, not from an unrenderable frequency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .collision import map_range
from .config import VibrationConfig

__all__ = [
    "StringVibration",
    "SubLine",
    "spatial_cycles",
    "required_segments",
    "mode_curves",
    "color_variant",
    "amplitude_px_for_force",
    "excite",
    "amplitude_at",
    "energy_at",
    "alive",
    "visible_hz",
    "envelope",
    "displacement",
    "curve_points",
]


@dataclass(frozen=True)
class StringVibration:
    """One excitation of one string."""

    amplitude: float  # world units at t0
    t0: float
    decay: float
    omega: float  # rad/s, visual fundamental
    phases: tuple[float, ...]  # inherited phase per mode (keeps motion continuous)
    energy: float  # 1.0 for a hard pluck, 0..1 for brightness scaling
    freq_audio: float


def amplitude_px_for_force(force: float, cfg: VibrationConfig) -> float:
    """Light pluck -> ~4 px, hard pluck -> ~14 px at the reference width."""
    return cfg.light_amplitude_px + (cfg.heavy_amplitude_px - cfg.light_amplitude_px) * map_range(
        force, 0.0, 1.0
    )


def visible_hz(freq_audio: float, cfg: VibrationConfig, fps: float | None = None) -> float:
    """Monotonic compressed pitch -> visible frequency, rate-capped."""
    raw = float(freq_audio) / max(1e-6, cfg.freq_divisor)
    f = float(np.clip(raw, cfg.freq_vis_min, cfg.freq_vis_max))
    if fps and fps > 1.0:
        cap = max(1.0, cfg.fps_cap_ratio * fps)
        f = min(f, cap)
    return f


def _omega_ratios(cfg: VibrationConfig) -> tuple[float, ...]:
    return (1.0,) + tuple(cfg.harmonic_omega_ratios[: len(cfg.harmonics)])


def _mode_phases(cfg: VibrationConfig, vib: StringVibration | None, t: float) -> tuple[float, ...]:
    """Instantaneous phase of every mode at time ``t`` — the continuity source."""
    ratios = _omega_ratios(cfg)
    if vib is None:
        return tuple(0.0 for _ in ratios)
    return tuple(p + r * vib.omega * (t - vib.t0) for p, r in zip(vib.phases, ratios))


def excite(
    cfg: VibrationConfig,
    previous: StringVibration | None,
    freq_audio: float,
    amplitude_world: float,
    t: float,
    length: float,
) -> StringVibration:
    """(Re-)excite a string with phase continuity and a bounded amplitude."""
    omega = 2.0 * np.pi * visible_hz(freq_audio, cfg)
    # Offset each mode so that its instantaneous phase at t0 equals the phase the
    # previous oscillation had at that instant: retriggers stay continuous even
    # when the pitch (and therefore omega) changes.
    phases = _mode_phases(cfg, previous, t)
    amplitude = float(amplitude_world)
    if cfg.max_relative_amplitude > 0:
        amplitude = min(amplitude, cfg.max_relative_amplitude * max(1e-6, length))
    if previous is not None and alive(cfg, previous, t):
        # never *shrink* an already loudly vibrating string
        amplitude = max(amplitude, amplitude_at(cfg, previous, t))
    peak = float(cfg.heavy_amplitude_px / cfg.reference_width_px)
    return StringVibration(
        amplitude=amplitude,
        t0=t,
        decay=cfg.decay,
        omega=omega,
        phases=phases,
        energy=float(np.clip(amplitude / max(1e-9, peak), 0.0, 1.0)),
        freq_audio=float(freq_audio),
    )


def amplitude_at(cfg: VibrationConfig, vib: StringVibration, t: float) -> float:
    return vib.amplitude * float(np.exp(-vib.decay * max(0.0, t - vib.t0)))


def energy_at(cfg: VibrationConfig, vib: StringVibration, t: float) -> float:
    """0..1 brightness/afterimage weight for the current displacement."""
    px = amplitude_at(cfg, vib, t) * cfg.reference_width_px
    if px <= cfg.epsilon_px:
        return 0.0
    return float(np.clip(px / max(1e-9, cfg.heavy_amplitude_px), 0.0, 1.0))


def alive(cfg: VibrationConfig, vib: StringVibration | None, t: float) -> bool:
    if vib is None:
        return False
    return amplitude_at(cfg, vib, t) * cfg.reference_width_px > cfg.epsilon_px


def envelope(u):
    """Center-weighted shape: exactly 0 at both endpoints, 1 at the middle."""
    u_arr = np.asarray(u, dtype=float)
    env = np.abs(np.sin(np.pi * u_arr))
    return np.where((u_arr <= 0.0) | (u_arr >= 1.0), 0.0, env)


def mode_sum(
    cfg: VibrationConfig,
    vib: StringVibration,
    u,
    t: float,
    cycles: float | None = None,
    phase_offset: float = 0.0,
):
    """Bounded bracket S(u, t); |S| <= 1 by construction. Accepts arrays of u.

    ``cycles`` adds the dense oscilloscope carrier (R03 §5 C1). Spatial density
    and temporal frequency are separate controls: the carrier is fast in *space*
    while its temporal motion reuses the same slow, FPS-capped omega, so the
    waveform cannot alias in time.
    """
    tau = t - vib.t0
    u_arr = np.asarray(u, dtype=float)
    weights = [1.0] + list(cfg.harmonic_weights[: len(cfg.harmonics)])
    ratios = list(_omega_ratios(cfg))
    total = weights[0] * np.cos(vib.omega * tau + vib.phases[0] + phase_offset)
    for idx in range(1, len(weights)):
        k = cfg.harmonics[idx - 1]
        total = total + weights[idx] * np.sin(
            2.0 * np.pi * k * u_arr + ratios[idx] * vib.omega * tau + vib.phases[idx] + phase_offset
        )
    if cycles:
        w = float(cfg.carrier_weight)
        weights.append(w)
        total = total + w * np.sin(
            2.0 * np.pi * cycles * u_arr + cfg.carrier_omega_ratio * vib.omega * tau + phase_offset
        )
        # second, doubled carrier: produces the amplitude beats that read as an
        # ECG/scope trace instead of a plain sine wiggle
        w2 = float(cfg.carrier2_weight)
        weights.append(w2)
        total = total + w2 * np.sin(
            2.0 * np.pi * (2.0 * cycles) * u_arr
            + 0.70 * vib.omega * tau
            + phase_offset
            + cfg.carrier2_phase
        )
    return total / sum(weights)


def displacement(
    cfg: VibrationConfig,
    vib: StringVibration | None,
    u,
    t: float,
    cycles: float | None = None,
    phase_offset: float = 0.0,
    amplitude_scale: float = 1.0,
    envelope_power: float | None = None,
):
    """Signed perpendicular displacement in world units; exactly 0 at u=0,1."""
    u_arr = np.asarray(u, dtype=float)
    if vib is None:
        return np.zeros_like(u_arr)
    a = amplitude_at(cfg, vib, t) * float(amplitude_scale)
    if a * cfg.reference_width_px <= cfg.epsilon_px:
        return np.zeros_like(u_arr)
    p = cfg.envelope_power if envelope_power is None else envelope_power
    env = np.sin(np.pi * u_arr) ** p
    out = a * env * mode_sum(cfg, vib, u_arr, t, cycles=cycles, phase_offset=phase_offset)
    return np.where((u_arr <= 0.0) | (u_arr >= 1.0), 0.0, out)


# --------------------------------------------------------------- multi-wave
def spatial_cycles(cfg: VibrationConfig, length_world: float) -> int:
    """Cycles for a string of this on-screen length (R03 C1: ~16 for 300 px)."""
    px = float(length_world) * cfg.reference_width_px
    cycles = int(round(px / max(1.0, cfg.px_per_cycle)))
    return int(np.clip(cycles, cfg.cycles_min, cfg.cycles_max))


def required_segments(cfg: VibrationConfig, cycles: float) -> int:
    """Enough samples per cycle that the dense carrier cannot alias in space."""
    n = int(round(max(2.0, cycles) * max(4, cfg.samples_per_cycle)))
    return int(np.clip(max(n, cfg.segments), 24, cfg.max_segments))


def color_variant(color: tuple[int, int, int], hue_delta: float, value_scale: float):
    """A neighbouring shade of the string's own color (R04 §3.6)."""
    import colorsys

    from .palette import hsv_to_bgr

    b, g, r = (c / 255.0 for c in color)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hue = (h * 360.0 + hue_delta) % 360.0
    return hsv_to_bgr(hue, min(1.0, s), float(np.clip(v * value_scale, 0.0, 1.0)))


@dataclass(frozen=True)
class SubLine:
    """One of the 1/3/5 wave lines that make up a single vibrating string."""

    points: np.ndarray
    alpha: float
    glow: float
    width_scale: float
    color: tuple[int, int, int]


def _curve_for(
    cfg: VibrationConfig,
    vib: StringVibration | None,
    p0: np.ndarray,
    p1: np.ndarray,
    t: float,
    n: int,
    cycles: float | None,
    phase_offset: float,
    amplitude_scale: float,
) -> np.ndarray:
    us = np.linspace(0.0, 1.0, n + 1)
    direction = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
    pts = np.asarray(p0, dtype=float)[None, :] + us[:, None] * direction[None, :]
    if vib is not None:
        length = float(np.linalg.norm(direction))
        if length > 1e-9:
            normal = np.array([-direction[1], direction[0]], dtype=float) / length
            offsets = displacement(
                cfg,
                vib,
                us,
                t,
                cycles=cycles,
                phase_offset=phase_offset,
                amplitude_scale=amplitude_scale,
            )
            pts = pts + normal[None, :] * offsets[:, None]
    pts[0] = np.asarray(p0, dtype=float)
    pts[-1] = np.asarray(p1, dtype=float)
    return pts


def mode_curves(
    cfg: VibrationConfig,
    vib: StringVibration | None,
    p0: np.ndarray,
    p1: np.ndarray,
    color: tuple[int, int, int],
    t: float,
    n_lines: int,
    segments: int | None = None,
) -> list[SubLine]:
    """1, 3 or 5 interleaved wave lines sharing one envelope and both endpoints."""
    n_lines = int(n_lines)
    if n_lines not in (1, 3, 5):
        n_lines = 3 if n_lines > 1 else 1
    length = float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)))
    base_cycles = spatial_cycles(cfg, length)

    if vib is None or not alive(cfg, vib, t):
        n = required_segments(cfg, base_cycles)
        return [
            SubLine(
                points=_curve_for(cfg, None, p0, p1, t, n, None, 0.0, 1.0),
                alpha=1.0,
                glow=0.35,
                width_scale=1.0,
                color=color,
            )
        ]

    lines: list[SubLine] = []
    centre = (n_lines - 1) / 2.0
    for i in range(n_lines):
        offset = i - centre
        cycles = max(2.0, base_cycles * (1.0 + offset * cfg.subline_density_step))
        n = required_segments(cfg, cycles) if segments is None else int(segments)
        amp = float(cfg.subline_amplitude[i % len(cfg.subline_amplitude)])
        alpha = float(cfg.subline_alpha[i % len(cfg.subline_alpha)])
        glow = float(cfg.subline_glow[i % len(cfg.subline_glow)])
        value_scale = float(cfg.subline_value_scale[i % len(cfg.subline_value_scale)])
        lines.append(
            SubLine(
                points=_curve_for(
                    cfg, vib, p0, p1, t, n, cycles, offset * cfg.subline_phase_step, amp
                ),
                alpha=alpha,
                glow=glow,
                width_scale=alpha,
                color=color_variant(color, offset * cfg.subline_hue_step, value_scale),
            )
        )
    return lines


def curve_points(
    cfg: VibrationConfig,
    vib: StringVibration | None,
    p0: np.ndarray,
    p1: np.ndarray,
    t: float,
    segments: int | None = None,
) -> np.ndarray:
    """Sample the (possibly vibrating) string in world units.

    Endpoint rows are the exact endpoints — no rounding, no offset — because
    ``sin(pi*u)`` vanishes there and the displacement is forced to 0.
    """
    n = int(segments if segments is not None else cfg.segments)
    n = max(2, n)
    us = np.linspace(0.0, 1.0, n + 1)
    direction = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
    pts = np.asarray(p0, dtype=float)[None, :] + us[:, None] * direction[None, :]
    if vib is not None:
        length = float(np.linalg.norm(direction))
        if length > 1e-9:
            normal = np.array([-direction[1], direction[0]], dtype=float) / length
            offsets = displacement(cfg, vib, us, t)  # vectorised over u
            pts = pts + normal[None, :] * offsets[:, None]

    return pts
