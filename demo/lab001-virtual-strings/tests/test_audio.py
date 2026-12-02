"""Karplus-Strong synthesis and the non-blocking audio output (spec 4.5)."""

from __future__ import annotations

import numpy as np

from src.audio import AudioOutput, SynthEngine


def test_voice_is_bounded_and_does_not_grow(cfg):
    synth = SynthEngine(cfg)
    voice = synth.pluck(440.0, 1.0)
    expected = round(cfg.audio.sample_rate / 440.0)
    assert voice.buf.size == expected
    synth.render(512)
    assert voice.buf.size == expected


def test_max_voices_bounds_polyphony(cfg):
    cfg.audio.max_voices = 6
    synth = SynthEngine(cfg)
    for i in range(40):
        synth.pluck(200.0 + 10 * i, 1.0)
    assert synth.active_voices() <= 6
    assert synth.voice_steals == 40 - 6


def test_mix_never_clips(cfg):
    cfg.audio.max_voices = 32
    synth = SynthEngine(cfg)
    for i in range(32):
        synth.pluck(100.0 + 37.0 * i, 1.0)
    peak = 0.0
    for _ in range(8):
        block = synth.render(cfg.audio.blocksize)
        assert block.dtype == np.float32
        assert block.shape == (cfg.audio.blocksize, cfg.audio.channels)
        assert np.all(np.isfinite(block))
        peak = max(peak, float(np.max(np.abs(block))))
    assert peak <= 1.0


def test_pluck_does_not_block_and_decays(cfg):
    synth = SynthEngine(cfg)
    synth.pluck(220.0, 1.0)
    early = float(np.max(np.abs(synth.render(1024))))
    for _ in range(60):
        synth.render(1024)
    late = float(np.max(np.abs(synth.render(1024))))
    assert late < early


def test_short_decay_retires_the_voice(cfg):
    cfg.audio.t60_s = 0.05
    synth = SynthEngine(cfg)
    synth.pluck(600.0, 1.0)
    for _ in range(200):
        synth.render(512)
    assert synth.active_voices() == 0


def test_mute_outputs_silence(cfg):
    synth = SynthEngine(cfg)
    synth.pluck(300.0, 1.0)
    synth.render(512)
    synth.set_muted(True)
    block = synth.render(512)
    assert float(np.max(np.abs(block))) == 0.0


def test_pitch_follows_requested_frequency(cfg):
    synth = SynthEngine(cfg)
    synth.pluck(440.0, 1.0)
    samples = np.concatenate([synth.render(2048)[:, 0] for _ in range(4)])
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size)))
    freqs = np.fft.rfftfreq(samples.size, 1.0 / cfg.audio.sample_rate)
    peak = freqs[int(np.argmax(spectrum))]
    assert abs(peak - 440.0) / 440.0 < 0.05


def test_latency_proxy_is_recorded(cfg):
    cfg.audio.blocksize = 256
    synth = SynthEngine(cfg)
    synth.pluck(330.0, 0.5, now=100.0)
    synth.render(256, now=100.02)
    stats = synth.latency_stats()
    assert stats["count"] == 1
    assert 15.0 < stats["p50_ms"] < 25.0


def test_audio_output_silent_mode_when_disabled(cfg):
    cfg.audio.enabled = False
    output = AudioOutput(SynthEngine(cfg), cfg)
    assert output.start() is False
    assert output.mode == "silent"
    output.stop()


def test_audio_output_falls_back_to_silent_on_bad_device(cfg):
    cfg.audio.device = 9999  # no such device on a laptop
    cfg.audio.silent_if_unavailable = True
    synth = SynthEngine(cfg)
    output = AudioOutput(synth, cfg)
    started = output.start()
    assert started is False
    assert output.mode == "silent"
    assert output.error
    output.stop()


def test_voice_first_render_timestamp_tracks_start(cfg):
    synth = SynthEngine(cfg)
    voice = synth.pluck(500.0, 1.0, now=10.0)
    assert voice.first_render_ts is None
    synth.render(512, now=10.05)
    assert voice.first_render_ts == 10.05


def _reference_ks(freq: float, force: float, frames: int, cfg, seed: int = 1234):
    """Scalar reference implementation of one Karplus-Strong voice."""
    rng = np.random.default_rng(seed)
    sr = cfg.audio.sample_rate
    f = float(np.clip(freq, 20.0, sr / 4.0))
    period = max(2, int(round(sr / f)))
    buf = rng.uniform(-1.0, 1.0, period).astype(np.float32)
    buf[1:] = 0.5 * (buf[1:] + buf[:-1])
    gain = cfg.audio.voice_min_gain + (
        cfg.audio.voice_max_gain - cfg.audio.voice_min_gain
    ) * float(np.clip(force, 0.0, 1.0))
    t60 = max(0.05, float(cfg.audio.t60_s))
    rho = float(0.001 ** (1.0 / max(1.0, f * t60)))
    out = np.zeros(frames, dtype=np.float32)
    pos = 0
    for i in range(frames):
        cur = buf[pos]
        nxt = buf[(pos + 1) % period]
        buf[pos] = rho * 0.5 * (cur + nxt)
        out[i] = cur * gain
        pos = (pos + 1) % period
    return out, rho


def test_vectorised_render_matches_scalar_reference(cfg):
    frames = 4000
    reference, rho = _reference_ks(330.0, 0.7, frames, cfg)
    synth = SynthEngine(cfg, rng=np.random.default_rng(1234))
    voice = synth.pluck(330.0, 0.7)
    assert abs(voice.rho - rho) < 1e-9
    blocks = [synth.render(cfg.audio.blocksize)[:, 0] for _ in range(frames // cfg.audio.blocksize + 1)]
    rendered = np.concatenate(blocks)[:frames]
    # render() applies master gain then tanh, so apply the same to the reference
    expected = np.tanh(reference * cfg.audio.master_volume)
    assert np.allclose(expected, rendered, atol=1e-5)
