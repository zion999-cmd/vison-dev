"""R02 §4.3: oscilloscope vibration, luminous layers and their invariants."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.config import load_config
from src.string_engine import StringEngine
from src.vibration import (
    alive,
    amplitude_at,
    amplitude_px_for_force,
    curve_points,
    displacement,
    energy_at,
    envelope,
    excite,
    visible_hz,
)

DT = 1.0 / 30.0
P0 = np.array([0.20, 0.25])
P1 = np.array([0.80, 0.65])


def _cfg():
    return load_config().vibration


def _vib(cfg, freq=300.0, force=1.0, t=0.0, length=0.7):
    amp = amplitude_px_for_force(force, cfg) / cfg.reference_width_px
    return excite(cfg, None, freq, amp, t, length)


# ------------------------------------------------------------------ geometry
def test_endpoints_are_exact_in_every_layer(cfg=None):
    vib_cfg = _cfg()
    vib = _vib(vib_cfg)
    for t in (0.0, 0.05, 0.3, 1.0):
        for trail in range(5):
            pts = curve_points(vib_cfg, vib, P0, P1, t - trail * vib_cfg.trail_dt)
            assert np.allclose(pts[0], P0, atol=1e-12)
            assert np.allclose(pts[-1], P1, atol=1e-12)


def test_displacement_is_perpendicular_for_any_orientation():
    vib_cfg = _cfg()
    vib = _vib(vib_cfg)
    for p0, p1 in [
        (np.array([0.1, 0.5]), np.array([0.9, 0.5])),
        (np.array([0.5, 0.1]), np.array([0.5, 0.5])),
        (np.array([0.1, 0.1]), np.array([0.6, 0.5])),
        (np.array([0.8, 0.2]), np.array([0.3, 0.45])),
    ]:
        pts = curve_points(vib_cfg, vib, p0, p1, 0.02, segments=16)
        direction = p1 - p0
        normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
        rest = p0[None, :] + np.linspace(0, 1, 17)[:, None] * direction[None, :]
        offsets = pts - rest
        # every deviation is parallel to the normal (perpendicular to the string)
        cross = offsets[:, 0] * normal[1] - offsets[:, 1] * normal[0]
        assert np.allclose(cross, 0.0, atol=1e-12)


def test_envelope_peaks_in_the_middle_and_is_zero_at_the_ends():
    env = envelope(np.linspace(0, 1, 101))
    assert env[0] == 0.0 and env[-1] == 0.0
    assert env[50] == pytest.approx(1.0)
    assert env[50] > env[25] > env[10] > 0.0
    mid = np.argmax(env)
    assert 40 <= mid <= 60


def test_displacement_is_bounded_by_the_envelope():
    vib_cfg = _cfg()
    vib = _vib(vib_cfg)
    for t in np.linspace(0.0, 2.0, 40):
        amp = amplitude_at(vib_cfg, vib, t)
        us = np.linspace(0, 1, 201)
        d = displacement(vib_cfg, vib, us, t)
        assert np.all(np.abs(d) <= amp * envelope(us) + 1e-12)


def test_harmonics_add_fine_structure_but_stay_bounded():
    """The fine texture must be in the waveform, not just claimed in the config."""
    from dataclasses import replace

    vib_cfg = _cfg()
    plain_cfg = replace(vib_cfg, harmonic_weights=(0.0, 0.0, 0.0))
    vib = _vib(vib_cfg, force=1.0)
    us = np.linspace(0.02, 0.98, 400)
    rich = displacement(vib_cfg, vib, us, 0.01)
    plain = displacement(plain_cfg, vib, us, 0.01)

    def extrema(values):
        d = np.diff(values)
        return int(np.sum(np.diff(np.sign(d)) != 0))

    assert extrema(rich) > extrema(plain), "harmonics added no spatial structure"
    assert np.max(np.abs(rich - plain)) > 0.15 * np.max(np.abs(rich))
    amp = amplitude_at(vib_cfg, vib, 0.01)
    assert np.all(np.abs(rich) <= amp * envelope(us) + 1e-12)


# --------------------------------------------------------------- time / decay
def test_elapsed_time_invariance():
    """Same state + same absolute time -> identical geometry, however it was built."""
    vib_cfg = _cfg()
    a = _vib(vib_cfg, t=0.0)
    b = _vib(vib_cfg, t=0.0)
    for t in (0.0, 0.17, 0.61):
        assert np.allclose(curve_points(vib_cfg, a, P0, P1, t), curve_points(vib_cfg, b, P0, P1, t))


def test_damping_and_energy_decay():
    vib_cfg = _cfg()
    vib = _vib(vib_cfg)
    amps = [amplitude_at(vib_cfg, vib, t) for t in (0.0, 0.3, 0.8, 1.5)]
    assert amps[0] > amps[1] > amps[2] > amps[3]
    energies = [energy_at(vib_cfg, vib, t) for t in (0.0, 0.5, 1.5, 4.0)]
    assert energies[0] == pytest.approx(1.0, abs=0.01)
    assert energies[0] > energies[1] > energies[2] >= energies[3] == 0.0
    assert alive(vib_cfg, vib, 0.0) is True
    assert alive(vib_cfg, vib, 5.0) is False


def test_no_idle_oscillation():
    vib_cfg = _cfg()
    rest = curve_points(vib_cfg, None, P0, P1, 12.34)
    expected = P0[None, :] + np.linspace(0, 1, len(rest))[:, None] * (P1 - P0)[None, :]
    assert np.allclose(rest, expected)
    assert displacement(vib_cfg, None, 0.5, 12.34) == 0.0


def test_repeated_plucks_stay_bounded_and_continuous():
    vib_cfg = _cfg()
    vib = None
    peak = vib_cfg.heavy_amplitude_px / vib_cfg.reference_width_px
    for i in range(200):
        t = i * 0.005
        vib = excite(vib_cfg, vib, 200.0 + (i % 7) * 90.0, peak, t, 0.5)
        assert amplitude_at(vib_cfg, vib, t) <= peak + 1e-12
    # phase continuity: one sample step at the last retrigger must not jump
    t = 200 * 0.005
    before = displacement(vib_cfg, vib, 0.5, t - 1e-4)
    after = displacement(vib_cfg, vib, 0.5, t + 1e-4)
    assert abs(after - before) < 1e-3


def test_amplitude_is_bounded_by_string_length():
    vib_cfg = _cfg()
    vib = excite(vib_cfg, None, 800.0, 1.0, 0.0, length=0.02)
    assert vib.amplitude <= vib_cfg.max_relative_amplitude * 0.02 + 1e-12


# ------------------------------------------------------------- visible rate
def test_visible_rate_is_monotonic_and_capped():
    vib_cfg = _cfg()
    rates = [visible_hz(f, vib_cfg) for f in (80, 200, 400, 800, 1200)]
    assert rates == sorted(rates)
    assert rates[0] >= vib_cfg.freq_vis_min and rates[-1] <= vib_cfg.freq_vis_max
    # low FPS caps the visible rate (anti-alias), never raises it
    slow = visible_hz(1200.0, vib_cfg, fps=15.0)
    assert slow <= 0.30 * 15.0 + 1e-9
    assert visible_hz(1200.0, vib_cfg, fps=60.0) >= slow


def test_shorter_strings_vibrate_faster():
    vib_cfg = _cfg()
    short = visible_hz(1200.0, vib_cfg, fps=60.0)
    long = visible_hz(120.0, vib_cfg, fps=60.0)
    assert short > long


def test_light_and_heavy_plucks_differ_in_amplitude():
    vib_cfg = _cfg()
    light = amplitude_px_for_force(0.0, vib_cfg)
    heavy = amplitude_px_for_force(1.0, vib_cfg)
    assert light == pytest.approx(vib_cfg.light_amplitude_px)
    assert heavy == pytest.approx(vib_cfg.heavy_amplitude_px)
    assert heavy > light * 2
