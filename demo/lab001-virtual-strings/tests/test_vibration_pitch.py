"""Damped visual vibration and the length -> pitch mapping (spec 4.5 / 4.6)."""

from __future__ import annotations

import numpy as np

from conftest import add_string
from src.string_engine import StringEngine
from src.vibration import amplitude_for_force, excite, visual_omega


def test_endpoints_never_move(cfg):
    vib = excite(None, cfg.vibration.max_amplitude, 220.0, 0.0, cfg.vibration)
    for t in (0.0, 0.01, 0.05, 0.2, 1.0):
        assert vib.offset(0.0, t) == 0.0
        assert vib.offset(1.0, t) == 0.0


def test_amplitude_decays_and_dies(cfg):
    vib = excite(None, cfg.vibration.max_amplitude, 440.0, 0.0, cfg.vibration)
    early = vib.current_amplitude(0.0)
    mid = vib.current_amplitude(0.3)
    late = vib.current_amplitude(2.0)
    assert early > mid > late
    assert vib.alive(0.0, cfg.vibration.epsilon) is True
    assert vib.alive(6.0, cfg.vibration.epsilon) is False


def test_stronger_pluck_gives_larger_amplitude(cfg):
    weak = amplitude_for_force(0.1, cfg.vibration)
    none = amplitude_for_force(0.0, cfg.vibration)
    strong = amplitude_for_force(1.0, cfg.vibration)
    assert strong > weak > none
    assert np.isclose(none, cfg.vibration.min_amplitude, atol=1e-12)
    assert np.isclose(strong, cfg.vibration.max_amplitude, atol=1e-12)


def test_reexcitation_never_shrinks_an_active_string(cfg):
    vib = excite(None, cfg.vibration.max_amplitude, 300.0, 0.0, cfg.vibration)
    weaker = excite(vib, cfg.vibration.min_amplitude, 300.0, 0.05, cfg.vibration)
    assert weaker.current_amplitude(0.05) >= vib.current_amplitude(0.05)


def test_visual_frequency_is_decoupled_and_bounded(cfg):
    low = visual_omega(80.0, cfg.vibration) / (2 * np.pi)
    high = visual_omega(1200.0, cfg.vibration) / (2 * np.pi)
    assert cfg.vibration.freq_vis_min <= low <= cfg.vibration.freq_vis_max
    assert cfg.vibration.freq_vis_min <= high <= cfg.vibration.freq_vis_max
    assert high > low  # still tracks pitch, but inside the anti-alias band


def test_frequency_decreases_with_length(cfg):
    eng = StringEngine(cfg)
    lengths = [0.8, 0.5, 0.3, 0.1]
    freqs = []
    for length in lengths:
        s = add_string(eng, (0.1, 0.5), (0.1 + length, 0.5), cfg)
        freqs.append(s.frequency(cfg))
    assert freqs == sorted(freqs)
    assert all(f < 800 for f in freqs[:2])


def test_frequency_clamps(cfg):
    eng = StringEngine(cfg)
    long_string = add_string(eng, (0.0, 0.5), (5.0, 0.5), cfg)
    short_string = add_string(eng, (0.0, 0.5), (0.0005, 0.5), cfg)
    assert long_string.frequency(cfg) == cfg.strings.freq_min
    assert short_string.frequency(cfg) == cfg.strings.freq_max


def test_frequency_uses_one_shared_scale_not_per_axis_normalisation(cfg):
    """A horizontal string keeps its pitch when the display aspect changes."""
    eng = StringEngine(cfg)
    s = add_string(eng, (0.2, 0.3), (0.8, 0.3), cfg)
    before = s.frequency(cfg)
    assert np.isclose(s.length, 0.6)
    eng.remap_aspect(720 / 1280, 1080 / 1920)  # same aspect: no change at all
    assert np.isclose(s.frequency(cfg), before)
    eng.remap_aspect(720 / 1280, 1.0)
    assert np.isclose(s.frequency(cfg), before)  # horizontal span unaffected by y scaling
    assert np.isclose(s.length, 0.6)


def test_remap_aspect_keeps_relative_screen_position(cfg):
    eng = StringEngine(cfg)
    s = add_string(eng, (0.2, 0.3), (0.8, 0.3), cfg)
    old = 720 / 1280
    new = 900 / 1440
    v_before = s.p0[1] / old
    eng.remap_aspect(old, new)
    assert np.isclose(s.p0[1] / new, v_before)
    assert np.isclose(s.p0[0], 0.2)
