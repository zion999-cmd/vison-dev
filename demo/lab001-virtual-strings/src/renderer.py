"""Canvas rendering: neon strings, oscilloscope afterimages, hand skeleton.

Layer order (bottom → top):

1. camera frame (already mirrored / crop-scaled by the single ViewTransform)
2. **glow**: one shared buffer, only the string bounding boxes are blurred and
   added back to the frame — a full frame is never blurred per string
3. **afterimages**: phase-history curves of the same vibration, diminishing
   opacity, each pinned to the same two endpoints
4. **core**: thin saturated line, width tapering towards the fixed ends, with a
   dark contrast outline so a bright camera background cannot erase it
5. endpoints, pending-creation preview, hand skeleton, gauge, HUD

Everything is drawn in world units and mapped through the one transform, so what
is drawn is exactly the geometry the collision test uses. The vibration
displacement is taken from :mod:`src.vibration`, never recomputed here.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .camera import ViewTransform
from .config import AppConfig
from .hand_motion import HandInput, HandState
from .string_engine import StringEngine, VString
from .vibration import alive, amplitude_at, curve_points, energy_at

HAND_COLORS = {"L": (255, 200, 60), "R": (200, 80, 255)}
FINGERTIPS = (4, 8, 12, 16, 20)
PALM_JOINTS = (0, 5, 9, 13, 17)
THUMB_TIP = 4
INDEX_TIP = 8

#: Standard MediaPipe 21-landmark hand connections (palm + every finger).
HAND_SKELETON = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

GAUGE_COLORS = {
    "PINCHED": (60, 255, 60),
    "PINCHED?": (60, 200, 255),
    "CLOSING": (255, 220, 120),
    "OPENING": (255, 200, 160),
    "OPEN": (200, 200, 200),
    "INVALID": (120, 120, 255),
    "LOST": (60, 60, 220),
}


def _scale_color(color, alpha: float):
    return tuple(int(max(0, min(255, c * alpha))) for c in color)


class Renderer:
    def __init__(self, cfg: AppConfig, transform: ViewTransform):
        self.cfg = cfg
        self.transform = transform
        self.show_hud = cfg.render.show_hud
        self.show_skeleton = cfg.render.show_skeleton
        self.show_debug = cfg.render.show_debug
        self._glow: np.ndarray | None = None
        self._dirty: list[tuple[int, int, int, int]] = []
        self._occ: set[tuple[int, int]] = set()
        self.render_ms = 0.0

    # ------------------------------------------------------------------ utils
    def _text(self, canvas, text, pos, color, scale: float, panel: bool = False) -> None:
        """Thin text; contrast comes from a small translucent panel, not from a
        thick outline. ``thickness=2`` on putText costs ~1.2 ms per long line on
        this machine versus ~0.07 ms at thickness 1, so the outline is banned."""
        x, y = int(pos[0]), int(pos[1])
        if panel:
            size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            x0, y0 = max(0, x - 3), max(0, y - size[1] - 3)
            x1, y1 = min(canvas.shape[1], x + size[0] + 3), min(canvas.shape[0], y + 4)
            if x1 > x0 and y1 > y0:
                roi = canvas[y0:y1, x0:x1]
                roi[:] = (roi.astype(np.uint16) * 45 // 100).astype(np.uint8)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def _px(self, point) -> tuple[int, int]:
        return self.transform.to_pixels(point)

    def _poly(self, points_world: np.ndarray) -> np.ndarray:
        scale = self.transform.out_w
        pts = np.empty((points_world.shape[0], 2), dtype=np.int32)
        pts[:, 0] = np.rint(points_world[:, 0] * scale).astype(np.int32)
        pts[:, 1] = np.rint(points_world[:, 1] * scale).astype(np.int32)
        return pts.reshape(-1, 1, 2)

    def _poly_glow(self, points_world: np.ndarray) -> np.ndarray:
        d = max(1, int(self.cfg.vibration.glow_downscale))
        scale = self.transform.out_w / float(d)
        pts = np.empty((points_world.shape[0], 2), dtype=np.int32)
        pts[:, 0] = np.rint(points_world[:, 0] * scale).astype(np.int32)
        pts[:, 1] = np.rint(points_world[:, 1] * scale).astype(np.int32)
        return pts.reshape(-1, 1, 2)

    def _glow_shape(self, shape) -> tuple[int, int, int]:
        d = max(1, int(self.cfg.vibration.glow_downscale))
        h, w = shape[0], shape[1]
        return (max(1, h // d), max(1, w // d), shape[2])

    def _glow_buffer(self, shape) -> np.ndarray:
        target = self._glow_shape(shape)
        if self._glow is None or self._glow.shape != target:
            self._glow = np.zeros(target, dtype=np.uint8)
            self._dirty = []
        return self._glow

    def _clear_glow(self) -> None:
        if self._glow is None:
            return
        for x0, y0, x1, y1 in self._dirty:
            self._glow[y0:y1, x0:x1] = 0
        self._dirty = []

    def _mark_dirty(self, rect) -> None:
        x0, y0, x1, y1 = rect
        h, w = self._glow.shape[:2]
        rect = (
            int(max(0, x0)),
            int(max(0, y0)),
            int(min(w, x1)),
            int(min(h, y1)),
        )
        if rect[2] > rect[0] and rect[3] > rect[1]:
            self._dirty.append(rect)

    def _glow_color(self, color, alpha: float):
        """Color written into the glow buffer, with the global strength baked in."""
        return _scale_color(color, alpha * float(self.cfg.vibration.glow_strength))

    def _compose_glow(self, canvas: np.ndarray, rect, strength: float = 1.0) -> None:
        """Blur only this rectangle and add it back.

        The shared glow buffer lives at ``1/glow_downscale`` resolution: blurring
        a downscaled buffer is ~9x cheaper at downscale 3 and is exactly what a
        soft halo needs anyway (it is upsampled before compositing). Nothing is
        ever blurred at full frame size, and work stays inside each string's
        bounding box.
        """
        x0, y0, x1, y1 = rect
        if x1 <= x0 or y1 <= y0 or strength <= 0.0:
            return
        d = max(1, int(self.cfg.vibration.glow_downscale))
        gx0, gy0 = x0 // d, y0 // d
        gx1 = min(self._glow.shape[1], (x1 + d - 1) // d)
        gy1 = min(self._glow.shape[0], (y1 + d - 1) // d)
        if gx1 <= gx0 or gy1 <= gy0:
            return
        roi = self._glow[gy0:gy1, gx0:gx1]
        sigma = max(0.6, self.cfg.vibration.glow_sigma / d)
        blurred = cv2.GaussianBlur(roi, (0, 0), sigma)
        upscaled = cv2.resize(blurred, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        # Strength is already baked into the glow buffer (see _glow_color), so this
        # is a plain saturating add: monochrome add on uint8, no float conversion,
        # and saturation keeps the composite bounded.
        cv2.add(canvas[y0:y1, x0:x1], upscaled, dst=canvas[y0:y1, x0:x1])

    # ------------------------------------------------------------------ draw
    def draw(
        self,
        canvas: np.ndarray,
        engine: StringEngine,
        hands: Sequence[HandInput],
        stats: dict,
        now: float,
        debug: bool | None = None,
    ) -> np.ndarray:
        out = canvas
        glow = self._glow_buffer(out.shape)
        self._clear_glow()
        fps = float(stats.get("fps_track") or stats.get("fps_camera") or 0.0)

        self._occ = {(sid, end) for (sid, end) in engine.occ}
        for string in engine.strings:
            self._draw_string(out, glow, string, now, fps)

        if engine.pending is not None:
            self._draw_pending(out, engine, now)

        debug_on = self.show_debug if debug is None else debug
        for hand in hands:
            self._draw_hand(out, hand, debug_on)

        self._compose_glow_batch(out)
        self._dirty = []

        if self.show_hud:
            self._draw_hud(out, engine, hands, stats)
        return out

    def _compose_glow_batch(self, canvas: np.ndarray) -> None:
        """Composite the glow buffer.

        Few strings: one blur per string box (cheapest for the common case).
        Many strings: a single blur over the union box, because per-string
        upsampling stops paying off past a handful of boxes.
        """
        if not self._dirty:
            return
        if len(self._dirty) > 4:
            x0 = min(r[0] for r in self._dirty)
            y0 = min(r[1] for r in self._dirty)
            x1 = max(r[2] for r in self._dirty)
            y1 = max(r[3] for r in self._dirty)
            self._compose_glow(canvas, (x0, y0, x1, y1))
            return
        for rect in self._dirty:
            self._compose_glow(canvas, rect)

    # ---------------------------------------------------------------- strings
    def _thickness_profile(self, n: int) -> list[tuple[int, int, int]]:
        """(start, end, thickness) chunks that taper towards both ends."""
        cfg = self.cfg.vibration
        chunks = 3
        per = max(1, n // chunks)
        out = []
        for ci in range(chunks):
            i0 = ci * per
            i1 = n if ci == chunks - 1 else min(n, (ci + 1) * per)
            mid_u = (0.5 * (i0 + i1)) / n
            t = cfg.core_thickness * (np.sin(np.pi * mid_u) ** cfg.taper_power)
            out.append((i0, i1, max(1, int(round(t)))))
        return out

    def _draw_string(self, canvas, glow, string: VString, t: float, fps: float) -> None:
        cfg = self.cfg.vibration
        color = string.color
        live = alive(cfg, string.vibration, t)

        if not live:
            pts = curve_points(cfg, None, string.p0, string.p1, t)
            poly = self._poly(pts)
            # idle: restrained soft halo + thin saturated core, no oscillation
            cv2.polylines(glow, [self._poly_glow(pts)], False, self._glow_color(color, 0.30),
                          max(1, 3 // max(1, int(cfg.glow_downscale))), cv2.LINE_AA)
            cv2.polylines(canvas, [poly], False, (0, 0, 0), cfg.idle_thickness + 1, cv2.LINE_AA)
            cv2.polylines(canvas, [poly], False, color, cfg.idle_thickness, cv2.LINE_AA)
            self._mark_dirty(self._rect_for(pts, 3 * cfg.glow_sigma + 6))
            self._draw_endpoints(canvas, string, lit=0.0)
            return

        energy = energy_at(cfg, string.vibration, t)
        n = cfg.segments
        f_vis = max(0.5, string.vibration.omega / (2.0 * np.pi))
        trail_dt = 1.0 / (f_vis * max(1.0, cfg.trail_phase_divisor))

        # --- afterimages: same string at earlier times (phase history) -------
        trails = int(cfg.trails * (0.5 + 0.5 * energy))
        for i in range(trails, 0, -1):
            t_hist = t - i * trail_dt
            if t_hist < string.vibration.t0:
                continue
            pts = curve_points(cfg, string.vibration, string.p0, string.p1, t_hist, segments=cfg.segments // 2)
            alpha = float(
                cfg.trail_min_alpha + (1.0 - cfg.trail_min_alpha) * energy * (1.0 - i / (trails + 1))
            )
            cv2.polylines(
                glow,
                [self._poly_glow(pts)],
                False,
                self._glow_color(color, 0.85 * alpha),
                max(1, 4 // max(1, int(cfg.glow_downscale))),
                cv2.LINE_AA,
            )

        # --- current waveform: glow halo, dark outline, tapered bright core ---
        pts = curve_points(cfg, string.vibration, string.p0, string.p1, t)
        poly = self._poly(pts)
        cv2.polylines(
            glow,
            [self._poly_glow(pts)],
            False,
            self._glow_color(color, 0.95),
            max(1, int(cfg.glow_thickness) // max(1, int(cfg.glow_downscale))),
            cv2.LINE_AA,
        )
        cv2.polylines(canvas, [poly], False, (0, 0, 0), cfg.core_thickness + 2, cv2.LINE_AA)
        for i0, i1, thickness in self._thickness_profile(n):
            chunk = poly[i0 : i1 + 1]
            if len(chunk) >= 2:
                cv2.polylines(canvas, [chunk], False, color, thickness, cv2.LINE_AA)
        # brighter middle highlight for heavy plucks (one thin line only)
        if energy > 0.7:
            hot = self._poly(pts[int(n * 0.3) : int(n * 0.7) + 1])
            if len(hot) >= 2:
                cv2.polylines(canvas, [hot], False, (255, 255, 255), 1, cv2.LINE_AA)

        self._mark_dirty(self._rect_for(pts, 3 * cfg.glow_sigma + int(cfg.glow_thickness) + 6))
        self._draw_endpoints(canvas, string, lit=energy)

    def _rect_for(self, pts_world: np.ndarray, margin: int) -> tuple[int, int, int, int]:
        px = self._poly(pts_world).reshape(-1, 2)
        return (
            int(px[:, 0].min()) - margin,
            int(px[:, 1].min()) - margin,
            int(px[:, 0].max()) + margin,
            int(px[:, 1].max()) + margin,
        )

    def _draw_endpoints(self, canvas, string: VString, lit: float) -> None:
        radius = self.cfg.render.endpoint_radius
        for point, occupied in ((string.p0, (string.id, 0) in self._occ), (string.p1, (string.id, 1) in self._occ)):
            px = self._px(point)
            cv2.circle(canvas, px, radius, (0, 0, 0), -1, cv2.LINE_AA)
            fill = string.color if lit > 0.0 else _scale_color(string.color, 0.85)
            cv2.circle(canvas, px, max(2, radius - 3), fill, -1, cv2.LINE_AA)
            if occupied:
                cv2.circle(canvas, px, radius + 4, (255, 255, 255), 1, cv2.LINE_AA)

    # ---------------------------------------------------------------- pending
    def _draw_pending(self, canvas, engine: StringEngine, now: float) -> None:
        pending = engine.pending
        pts = np.array([pending.p0, pending.p1])
        poly = self._poly(pts)
        cv2.polylines(canvas, [poly], False, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(canvas, [poly], False, pending.color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(canvas, self._px(p), self.cfg.render.endpoint_radius + 2, pending.color, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ hands
    def _draw_hand(self, canvas, hand: HandInput, debug: bool) -> None:
        if hand.lost or not hand.observed or hand.landmarks is None:
            if hand.index_tip is not None:
                px = self._px(hand.index_tip)
                cv2.putText(canvas, f"{hand.hand_id} LOST", (px[0] + 8, px[1]), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (60, 60, 220), 2, cv2.LINE_AA)
            return

        color = HAND_COLORS.get(hand.hand_id, (255, 255, 255))
        landmarks = hand.landmarks
        cfg = self.cfg.render

        if self.show_skeleton:
            for a, b in HAND_SKELETON:
                cv2.line(canvas, self._px(landmarks[a]), self._px(landmarks[b]), (0, 0, 0),
                         cfg.skeleton_thickness + 2, cv2.LINE_AA)
            for a, b in HAND_SKELETON:
                cv2.line(canvas, self._px(landmarks[a]), self._px(landmarks[b]),
                         _scale_color(color, 0.85), cfg.skeleton_thickness, cv2.LINE_AA)
            for idx, point in enumerate(landmarks):
                px = self._px(point)
                if idx in FINGERTIPS:
                    cv2.circle(canvas, px, 5, color, -1, cv2.LINE_AA)
                    cv2.circle(canvas, px, 7, (255, 255, 255), 1, cv2.LINE_AA)
                elif idx in PALM_JOINTS:
                    cv2.circle(canvas, px, 4, color, -1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, px, cfg.joint_radius, _scale_color(color, 0.8), -1, cv2.LINE_AA)

        # interaction markers are always visible (thumb/index + pointer + gauge)
        thumb = landmarks[THUMB_TIP]
        index = landmarks[INDEX_TIP]
        state = hand.gauge_state
        gauge_color = GAUGE_COLORS.get(state, (200, 200, 200))
        if not self.show_skeleton:
            for point in (thumb, index):
                cv2.circle(canvas, self._px(point), 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(canvas, self._px(point), 5, color, -1, cv2.LINE_AA)

        thickness = 2 if hand.pinch_active else 1
        cv2.line(canvas, self._px(thumb), self._px(index), (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.line(canvas, self._px(thumb), self._px(index), gauge_color, thickness, cv2.LINE_AA)

        pointer = self._px(index)
        cv2.circle(canvas, pointer, self.cfg.render.fingertip_radius + 4, gauge_color, 1, cv2.LINE_AA)

        if debug:
            self._draw_debug_hand(canvas, hand, gauge_color, thumb, index)
        else:
            label_point = self._px(0.5 * (thumb + index))
            text = state if hand.measurement_valid else f"{state}:{hand.invalid_reason}"
            self._text(canvas, text, (label_point[0] + 10, label_point[1] - 8), gauge_color, 0.42, panel=True)

    def _draw_debug_hand(self, canvas, hand: HandInput, gauge_color, thumb, index) -> None:
        landmarks = hand.landmarks
        for idx in FINGERTIPS + PALM_JOINTS:
            px = self._px(landmarks[idx])
            self._text(canvas, str(idx), (px[0] + 5, px[1] - 5), (255, 255, 255), 0.33, panel=True)

        filtered = "-" if hand.pinch_ratio is None else f"{hand.pinch_ratio:.2f}"
        raw = "-" if hand.pinch_raw is None else f"{hand.pinch_raw:.2f}"
        r2d = "-" if hand.ratio_2d is None else f"{hand.ratio_2d:.2f}"
        r3d = "-" if hand.ratio_3d is None else f"{hand.ratio_3d:.2f}"
        vel = np.linalg.norm(hand.velocity)
        lines = [
            f"{hand.hand_id} {hand.gauge_state} phase={hand.pinch_phase}",
            f"ratio {filtered} raw {raw} [{hand.pinch_space}]",
            f"2d {r2d} 3d {r3d} palm {hand.palm_scale or 0:.3f}/{hand.palm_scale_3d or 0:.3f}",
            f"evid {hand.evidence}/{hand.evidence_window} valid={int(hand.measurement_valid)} {hand.invalid_reason}",
            f"tip {vel:4.2f} u/s handedness {hand.handedness_score:.2f}",
        ]
        anchor = self._px(landmarks[0])
        x = min(max(8, anchor[0] - 60), canvas.shape[1] - 300)
        y = max(70, anchor[1] - 90)
        for i, text in enumerate(lines):
            self._text(canvas, text, (x, y + i * 15), gauge_color, 0.4, panel=True)

    # ------------------------------------------------------------------- hud
    def _draw_hud(self, canvas, engine: StringEngine, hands: Sequence[HandInput], stats: dict) -> None:
        scale = self.cfg.render.hud_scale
        audio = stats.get("audio_mode", "?")
        lines = [
            f"FPS cam {stats.get('fps_camera', 0):5.1f}  track {stats.get('fps_track', 0):5.1f}  "
            f"infer {stats.get('infer_ms', 0):5.1f} ms  frame {stats.get('frame_ms', 0):5.1f} ms  "
            f"render {stats.get('render_ms', 0):4.1f} ms",
            f"strings {len(engine.strings):2d}  plucks {engine.pluck_count:4d}  "
            f"voices {stats.get('voices', 0):2d} (steal {stats.get('voice_steals', 0)})  audio {audio}",
            f"state {stats.get('interaction', 'IDLE')}  lost {stats.get('lost', 0)}  "
            f"identity {stats.get('identity', 0)}  skeleton {'on' if self.show_skeleton else 'off'}  "
            f"debug {'on' if self.show_debug else 'off'}",
        ]
        for hand in hands:
            state = "LOST" if hand.lost else hand.state.value
            lines.append(
                f"{hand.hand_id}: {state:7s} phase {hand.pinch_phase:8s} ratio "
                f"{'-' if hand.pinch_ratio is None else f'{hand.pinch_ratio:4.2f}'} "
                f"raw {'-' if hand.pinch_raw is None else f'{hand.pinch_raw:4.2f}'} "
                f"evid {hand.evidence}/{hand.evidence_window} "
                f"tip {np.linalg.norm(hand.velocity):5.2f} u/s "
                f"{'' if hand.measurement_valid else '[' + hand.invalid_reason + ']'}"
            )
        y = 20
        for i, text in enumerate(lines):
            color = (120, 255, 120) if i == 0 else (255, 255, 255)
            self._text(canvas, text, (10, y), color, scale)
            y += int(38 * scale)
        help_text = "F fullscreen | D debug | H skeleton | C clear | Z undo | M mute | ESC quit"
        self._text(canvas, help_text, (10, canvas.shape[0] - 12), (220, 220, 220), scale * 0.9)

    # -------------------------------------------------------------- bindings
