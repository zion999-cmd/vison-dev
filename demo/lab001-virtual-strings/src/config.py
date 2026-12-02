"""Configuration objects for LAB-001 Virtual Strings.

Loads ``config.yaml`` into plain dataclasses. Every tunable value in the
interaction contract lives here so the modules stay free of magic numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    mirror: bool = True


@dataclass
class DisplayConfig:
    fullscreen: bool = True
    target_width: int = 1280
    target_height: int = 720
    window_name: str = "LAB-001 Virtual Strings"


@dataclass
class TrackerConfig:
    model_path: str = "models/hand_landmarker.task"
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_detection_score: float = 0.65
    delegate: str = "CPU"
    running_mode: str = "VIDEO"


@dataclass
class GestureConfig:
    # -- pinch decision: explicit evidence counts over raw samples -----------
    pinch_enter: float = 0.18  # ratio below this counts as "closed"
    pinch_exit: float = 0.32  # ratio above this counts as "open"
    # Timestamp-aware evidence (R03 A2). A frame-count window stretched with the
    # frame rate (4-of-5 was 143 ms at 28 FPS but 400-500 ms at 10 FPS); these
    # windows bound the latency in *time* instead.
    enter_window_s: float = 0.20
    enter_min_samples: int = 3
    enter_fraction: float = 0.75
    exit_window_s: float = 0.10
    exit_min_samples: int = 2
    exit_fraction: float = 0.60
    max_sample_gap_s: float = 0.15  # older samples cannot back a decision
    strength_smoothing: float = 0.45  # EMA for the *displayed* pinch strength
    warmup_samples: int = 2  # no transition before this many valid samples
    pending_timeout_s: float = 0.6  # bounded lifespan of an unconsumed pinch intent
    # -- phases / features --------------------------------------------------
    max_feature_gap_s: float = 0.25  # velocity is only defined across short gaps
    opening_window_s: float = 0.25
    closing_ratio_span: float = 1.6  # CLOSING needs ratio < enter * span
    closing_velocity_max: float = 2.5  # candidate C: reject fast transients
    # -- measurement validity ----------------------------------------------
    pinch_space: str = "screen2d"  # "screen2d" | "world3d"
    palm_scale_min: float = 0.035  # screen2d gate (screen-width units)
    palm_scale_min_m: float = 0.030  # world3d gate (metres)
    # -- identity / tracking -----------------------------------------------
    palm_scale_points: Tuple[int, int] = (0, 9)
    max_jump: float = 0.35
    identity_stable_frames: int = 2
    lost_after_s: float = 0.15
    grace_s: float = 0.60
    min_separation_for_identity: float = 0.03
    # Screen-space pointer: the joint used as the pluck point / edit handle.
    pointer_landmark: int = 8


@dataclass
class InteractionConfig:
    capture_radius: float = 0.055
    min_string_len: float = 0.06
    max_strings: int = 16
    rearm_distance: float = 0.02
    rearm_time_s: float = 0.06
    max_frame_dt: float = 0.20
    pluck_min_normal_speed: float = 0.10
    pluck_speed_floor: float = 0.20
    pluck_speed_ceil: float = 3.50
    min_length_edit_eps: float = 0.001


@dataclass
class StringConfig:
    freq_k: float = 80.0
    freq_min: float = 80.0
    freq_max: float = 1200.0
    # Colors: a random start hue walked by the golden angle (~137.5 deg) with high
    # saturation/value, instead of sampling a small palette (which produced
    # near-duplicate neighbors). See src/palette.py.
    color_saturation: float = 0.95
    color_value: float = 1.0
    golden_angle: float = 137.5077640500378
    color_seed: float | None = None  # None -> random start hue; int for tests
    palette: Tuple[Tuple[int, int, int], ...] = ()  # optional explicit override


@dataclass
class VibrationConfig:
    """Oscilloscope-style damped vibration (R02 §4)."""

    # amplitude is authored in *pixels at the reference width*, then converted to
    # world units, so it scales with the viewport and not with resolution.
    light_amplitude_px: float = 4.0
    heavy_amplitude_px: float = 14.0
    reference_width_px: float = 1280.0
    max_relative_amplitude: float = 0.22  # never more than this fraction of length
    decay: float = 3.2  # 1/s, ~1.2 s to settle
    # pitch -> visible phase motion (monotonic, compressed, rate-capped)
    freq_divisor: float = 90.0
    freq_vis_min: float = 3.0
    freq_vis_max: float = 10.0
    fps_cap_ratio: float = 0.30  # f_vis <= ratio * presentation FPS
    # spatial fine structure: fundamental dominant, harmonics band-limited
    harmonics: Tuple[int, ...] = (3, 7, 11)
    harmonic_weights: Tuple[float, ...] = (0.34, 0.20, 0.11)
    harmonic_omega_ratios: Tuple[float, ...] = (0.55, 0.37, 0.28)
    # dense oscilloscope carrier (spatial, not temporal): R03 §5 C1
    carrier_weight: float = 1.05
    carrier2_weight: float = 0.42
    carrier2_phase: float = 1.7
    carrier_omega_ratio: float = 0.45
    # --- multi-wave modes (R04 §3.3) ---------------------------------------
    line_mode: int = 3  # 1 / 3 / 5, switchable at runtime with the 1/3/5 keys
    line_modes: Tuple[int, ...] = (1, 3, 5)
    live_line_budget: int = 4  # above this many vibrating strings, extras drop to 1 line
    envelope_power: float = 1.25  # sin(pi*u)**p
    # spatial density is derived from the on-screen length (R03 §5 C1)
    px_per_cycle: float = 19.0
    cycles_min: int = 4
    cycles_max: int = 26
    samples_per_cycle: int = 6  # >=6 samples per cycle: no spatial aliasing
    max_segments: int = 220
    subline_density_step: float = 0.28  # +-28% cycles between sub-lines
    # A carrier-phase offset must be a *fraction of a spatial cycle*, not a small
    # radian shift: 1.15 rad on a 16-cycle carrier moves the trace by only 2% of a
    # cycle, so the sub-lines overlapped into one thick line.
    subline_phase_step: float = 2.20  # radians between sub-lines (~0.35 cycle)
    subline_amplitude: Tuple[float, ...] = (1.0, 0.72, 0.86, 0.58, 0.74)
    subline_alpha: Tuple[float, ...] = (1.0, 0.55, 0.68, 0.42, 0.52)
    subline_glow: Tuple[float, ...] = (1.0, 0.45, 0.60, 0.32, 0.42)
    subline_hue_step: float = 9.0
    subline_value_scale: Tuple[float, ...] = (1.0, 0.82, 0.92, 0.74, 0.86)
    # luminous layers
    segments: int = 56  # minimum; the renderer raises it with the cycle count
    trails: int = 4
    trail_dt: float = 0.012  # nominal spacing (see trail_phase_divisor)
    trail_phase_divisor: float = 5.0  # trail spacing = 1 / (f_visible * this)
    trail_min_alpha: float = 0.12
    core_thickness: int = 2
    idle_thickness: int = 1
    taper_power: float = 0.55  # width taper towards the fixed ends
    # Two glow tiers: a saturated inner halo (3-5 px) plus a wide soft outer one
    # (8-14 px). R02's single narrow tier measured only +-2 px of visible halo and
    # was largely cancelled by the 2 px dark contrast outline.
    glow_thickness: int = 9  # outer stroke width (full-res px)
    glow_inner_px: float = 4.0
    glow_outer_px: float = 9.0
    glow_sigma_inner: float = 1.4  # full-res px
    glow_sigma_outer: float = 4.2
    glow_gain_inner: float = 1.0
    glow_gain_outer: float = 0.78
    glow_downscale: int = 3  # glow buffers at 1/3 res: ~9x cheaper blur
    glow_strength: float = 1.15  # "strong" preset
    glow_strength_weak: float = 0.55
    contrast_outline: int = 1  # px of dark support each side of the core
    epsilon_px: float = 0.35  # below this displacement a string is at rest


@dataclass
class AudioConfig:
    enabled: bool = True
    sample_rate: int = 48000
    blocksize: int = 512
    channels: int = 2
    max_voices: int = 24
    master_volume: float = 0.65
    voice_min_gain: float = 0.12
    voice_max_gain: float = 0.85
    t60_s: float = 3.0
    excitation: str = "noise"
    device: Any = None
    silent_if_unavailable: bool = True


@dataclass
class RenderConfig:
    string_thickness: int = 3
    glow_thickness: int = 11
    glow_alpha: float = 0.30
    endpoint_radius: int = 8
    fingertip_radius: int = 5
    show_hud: bool = True
    show_skeleton: bool = True  # full 21-landmark skeleton by default (R02 §6)
    show_debug: bool = False  # numeric labels / ratios / validity (D key)
    skeleton_thickness: int = 1
    joint_radius: int = 2
    hud_scale: float = 0.5


@dataclass
class LoggingConfig:
    dir: str = "logs"
    events_jsonl: bool = True
    level: str = "INFO"


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    interaction: InteractionConfig = field(default_factory=InteractionConfig)
    strings: StringConfig = field(default_factory=StringConfig)
    vibration: VibrationConfig = field(default_factory=VibrationConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    root: Path = field(default_factory=lambda: Path("."))

    def resolve(self, relative: str) -> Path:
        """Resolve a config-relative path against the project root."""
        p = Path(relative)
        return p if p.is_absolute() else (self.root / p)


def _build(dc_type, data: Dict[str, Any]):
    kwargs = {}
    for f in fields(dc_type):
        if f.name not in data:
            continue
        value = data[f.name]
        if is_dataclass(f.type) and isinstance(value, dict):  # pragma: no cover
            kwargs[f.name] = _build(f.type, value)
        else:
            kwargs[f.name] = value
    return dc_type(**kwargs)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load ``config.yaml``; falls back to dataclass defaults when absent."""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "config.yaml"
    path = Path(path)
    root = path.resolve().parent
    data: Dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

    sections = {}
    for f in fields(AppConfig):
        if f.name == "root":
            continue
        section = data.get(f.name, {}) or {}
        dc_type = f.default_factory  # type: ignore[misc]
        sections[f.name] = _build(dc_type, section)
    cfg = AppConfig(**sections)
    cfg.root = root
    # Normalise palette / palm points to tuples (yaml gives lists).
    cfg.strings.palette = tuple(tuple(int(c) for c in col) for col in cfg.strings.palette)
    cfg.gesture.palm_scale_points = tuple(int(i) for i in cfg.gesture.palm_scale_points)
    return cfg
