"""Canvas rendering: multi-wave neon strings, two-tier glow, hand skeleton.

Layer order (bottom → top):

1. camera frame (already mirrored / crop-scaled by the single ViewTransform)
2. **glow**: two shared low-resolution buffers — a saturated inner halo and a wide
   soft outer halo. Only the string bounding boxes are blurred and added back; a
   full frame is never blurred, and the buffers stay at 1/``glow_downscale``.
3. **afterimages**: phase-history curves of the same vibration, diminishing
   opacity, all pinned to the same two endpoints
4. **core**: 1/3/5 tapered bright lines (R04 §3.3) over a 1 px dark support so a
   bright camera background cannot erase them
5. endpoints, pending-creation preview, hand skeleton, dashed pinch gauge, HUD

R02's glow was almost invisible because the 2 px dark contrast outline sat on top
of the whole halo and the single glow tier was only ~2 px wide; both were fixed
here and are verified by pixel measurements in the tests (``test_glow_is_visible``).
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .camera import ViewTransform
from .config import AppConfig
from .hand_motion import HandInput, HandState
from .string_engine import StringEngine, VString
from .vibration import alive, curve_points, energy_at, mode_curves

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

#: Gauge colours are driven by explicit states, never by "active but unsure".
GAUGE_COLORS = {
    "PINCHED": (70, 255, 90),
    "PINCHED?": (60, 210, 255),
    "CLOSING": (70, 190, 255),
    "OPENING": (180, 220, 255),
    "OPEN": (200, 205, 210),
    "INVALID": (110, 110, 200),
    "LOST": (60, 60, 220),
}


def _scale_color(color, alpha: float):
    return tuple(int(max(0, min(255, c * alpha))) for c in color)


def _dash_pattern(points: np.ndarray, dash_px: float, gap_px: float) -> list[np.ndarray]:
    """Split a pixel polyline into dash segments (R03 §4, R04 §3.2)."""
    if len(points) < 2:
        return []
    pts = points.reshape(-1, 2).astype(np.float64)
    seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg_len.sum())
    period = max(1.0, dash_px + gap_px)
    if total < period * 0.6:  # too short for a pattern: one short mark at most
        return [pts] if total > 0 else []
    dashes: list[np.ndarray] = []
    pos_on_dash = True
    remaining = dash_px
    current: list[np.ndarray] = [pts[0]]
    for i in range(len(seg_len)):
        a, b = pts[i], pts[i + 1]
        seg = seg_len[i]
        consumed = 0.0
        while consumed < seg - 1e-9:
            step = min(remaining, seg - consumed)
            frac0, frac1 = consumed / seg, (consumed + step) / seg
            p0 = a + (b - a) * frac0
            p1 = a + (b - a) * frac1
            if pos_on_dash:
                current.append(p1)
            consumed += step
            remaining -= step
            if remaining <= 1e-9:
                if pos_on_dash and len(current) >= 2:
                    dashes.append(np.array(current))
                current = [p1]
                pos_on_dash = not pos_on_dash
                remaining = dash_px if pos_on_dash else gap_px
    if pos_on_dash and len(current) >= 2:
        dashes.append(np.array(current))
    return dashes


class Renderer:
    def __init__(self, cfg: AppConfig, transform: ViewTransform):
        self.cfg = cfg
        self.transform = transform
        self.show_hud = cfg.render.show_hud
        self.show_skeleton = cfg.render.show_skeleton
        self.show_debug = cfg.render.show_debug
        self.line_mode = int(cfg.vibration.line_mode)
        self.strong_glow = True
        self._glow_inner: np.ndarray | None = None
        self._glow_outer: np.ndarray | None = None
        self._dirty: list[tuple[int, int, int, int]] = []
        self._occ: set[tuple[int, int]] = set()
        self._canvas_shape = (0, 0, 3)
        self.render_ms = 0.0

    # ---------------------------------------------------------------- utils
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

    def glow_strength(self) -> float:
        v = self.cfg.vibration
        return float(v.glow_strength if self.strong_glow else v.glow_strength_weak)

    def _glow_color(self, color, alpha: float):
        return _scale_color(color, alpha * self.glow_strength())

    def _glow_shape(self, shape) -> tuple[int, int, int]:
        d = max(1, int(self.cfg.vibration.glow_downscale))
        return (max(1, shape[0] // d), max(1, shape[1] // d), shape[2])

    def _glow_buffers(self, shape) -> tuple[np.ndarray, np.ndarray]:
        target = self._glow_shape(shape)
        if self._glow_inner is None or self._glow_inner.shape != target:
            self._glow_inner = np.zeros(target, dtype=np.uint8)
            self._glow_outer = np.zeros(target, dtype=np.uint8)
            self._dirty = []
        return self._glow_inner, self._glow_outer

    def _clear_glow(self) -> None:
        for buf in (self._glow_inner, self._glow_outer):
            if buf is None:
                continue
            for x0, y0, x1, y1 in self._dirty:
                buf[y0:y1, x0:x1] = 0

    def _mark_dirty(self, rect) -> None:
        """Register a *canvas-space* rectangle to composite.

        NOTE: this must be clamped against the canvas, not against the glow
        buffer (which is 1/``glow_downscale`` of it). Clamping canvas coordinates
        with the buffer size silently emptied every rect, so the halo pass was
        never executed at all — that is why R02's glow was invisible.
        """
        x0, y0, x1, y1 = rect
        h, w = self._canvas_shape[:2]
        rect = (int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1)))
        if rect[2] > rect[0] and rect[3] > rect[1]:
            self._dirty.append(rect)

    # ---------------------------------------------------------------- glow
    def _compose_glow(self, canvas: np.ndarray, rect) -> None:
        """Blur this rectangle of each tier and add it back (saturating)."""
        x0, y0, x1, y1 = rect
        if x1 <= x0 or y1 <= y0:
            return
        v = self.cfg.vibration
        d = max(1, int(v.glow_downscale))
        gx0, gy0 = x0 // d, y0 // d
        gx1 = min(self._glow_inner.shape[1], (x1 + d - 1) // d)
        gy1 = min(self._glow_inner.shape[0], (y1 + d - 1) // d)
        if gx1 <= gx0 or gy1 <= gy0:
            return
        roi_canvas = canvas[y0:y1, x0:x1]
        for buf, sigma, gain in (
            (self._glow_inner, v.glow_sigma_inner / d, v.glow_gain_inner),
            (self._glow_outer, v.glow_sigma_outer / d, v.glow_gain_outer),
        ):
            roi = buf[gy0:gy1, gx0:gx1]
            if not roi.any():
                continue
            blurred = cv2.GaussianBlur(roi, (0, 0), max(0.6, sigma))
            up = cv2.resize(blurred, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            if gain != 1.0:
                up = cv2.convertScaleAbs(up, alpha=float(gain))
            # NOTE: never pass a slice view as cv2's dst — it is not contiguous,
            # and OpenCV then writes the composite to the wrong rows (measured as
            # dark stripes where the halo should be).
            roi_canvas[:] = cv2.add(roi_canvas, up)

    def _compose_glow_batch(self, canvas: np.ndarray) -> None:
        if not self._dirty:
            return
        if len(self._dirty) > 4:  # many strings: one union box is cheaper
            rect = (
                min(r[0] for r in self._dirty),
                min(r[1] for r in self._dirty),
                max(r[2] for r in self._dirty),
                max(r[3] for r in self._dirty),
            )
            self._compose_glow(canvas, rect)
            return
        for rect in self._dirty:
            self._compose_glow(canvas, rect)

    def _rect_for(self, pts_world: np.ndarray, margin: int) -> tuple[int, int, int, int]:
        px = self._poly(pts_world).reshape(-1, 2)
        return (
            int(px[:, 0].min()) - margin,
            int(px[:, 1].min()) - margin,
            int(px[:, 0].max()) + margin,
            int(px[:, 1].max()) + margin,
        )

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
        self._canvas_shape = out.shape
        inner, outer = self._glow_buffers(out.shape)
        self._clear_glow()
        fps = float(stats.get("fps_track") or stats.get("fps_camera") or 0.0)

        self._occ = {(sid, end) for (sid, end) in engine.occ}
        # Bounded quality fallback (R04 §6 perf note): the full 1/3/5-line
        # treatment is for the strings you are actually playing. When many strings
        # vibrate at once, only the most recently excited ones keep the extra
        # sub-lines, so the worst case stays inside the frame budget.
        live = [s for s in engine.strings if alive(self.cfg.vibration, s.vibration, now)]
        budget = int(self.cfg.vibration.live_line_budget)
        full_quality: set[int] = set()
        if len(live) > budget:
            newest = sorted(
                live, key=lambda s: s.vibration.t0 if s.vibration is not None else 0.0, reverse=True
            )
            full_quality = {s.id for s in newest[:budget]}
        for string in engine.strings:
            if string.id in full_quality or len(live) <= budget:
                self._draw_string(out, inner, outer, string, now, fps)
            else:
                self._draw_string(out, inner, outer, string, now, fps, max_lines=1)

        if engine.pending is not None:
            self._draw_pending(out, engine)

        debug_on = self.show_debug if debug is None else debug
        for hand in hands:
            self._draw_hand(out, hand, debug_on)

        self._compose_glow_batch(out)
        self._dirty = []

        if self.show_hud:
            self._draw_hud(out, engine, hands, stats)
        return out

    # --------------------------------------------------------------- strings
    def _taper(self, n: int, base: float, power: float) -> list[tuple[int, int, int]]:
        chunks = 3
        per = max(1, n // chunks)
        out = []
        for ci in range(chunks):
            i0 = ci * per
            i1 = n if ci == chunks - 1 else min(n, (ci + 1) * per)
            mid_u = (0.5 * (i0 + i1)) / n
            t = base * (np.sin(np.pi * mid_u) ** power)
            out.append((i0, i1, max(1, int(round(t)))))
        return out

    def _draw_string(
        self, canvas, glow_inner, glow_outer, string: VString, t: float, fps: float,
        max_lines: int | None = None,
    ) -> None:
        cfg = self.cfg.vibration
        color = string.color
        live = alive(cfg, string.vibration, t)
        n_lines = 1 if not live else min(self.line_mode, max_lines or self.line_mode)
        lines = mode_curves(cfg, string.vibration, string.p0, string.p1, color, t, n_lines)
        main = lines[0]

        if not live:
            poly = self._poly(main.points)
            cv2.polylines(glow_inner, [self._poly_glow(main.points)], False,
                          self._glow_color(color, 0.30), max(1, 3 // max(1, cfg.glow_downscale)),
                          cv2.LINE_AA)
            cv2.polylines(canvas, [poly], False, (0, 0, 0), cfg.idle_thickness + 2 * cfg.contrast_outline,
                          cv2.LINE_AA)
            cv2.polylines(canvas, [poly], False, color, cfg.idle_thickness, cv2.LINE_AA)
            self._mark_dirty(self._rect_for(main.points, 3 * cfg.glow_sigma_outer + 8))
            self._draw_endpoints(canvas, string, lit=0.0)
            return

        energy = energy_at(cfg, string.vibration, t)
        d = max(1, cfg.glow_downscale)

        # --- glow: inner (saturated, narrow) + outer (soft, wide) -------------
        for line in lines:
            gpoly = self._poly_glow(line.points)
            inner_w = max(1, int(round(cfg.glow_inner_px * 0.8 / d)))
            outer_w = max(1, int(round(cfg.glow_outer_px / d)))
            cv2.polylines(glow_inner, [gpoly], False, self._glow_color(line.color, 0.95 * line.glow),
                          inner_w, cv2.LINE_AA)
            cv2.polylines(glow_outer, [gpoly], False, self._glow_color(line.color, 0.55 * line.glow),
                          outer_w, cv2.LINE_AA)

        # --- afterimages: earlier phases of the main line ---------------------
        f_vis = max(0.5, string.vibration.omega / (2.0 * np.pi))
        trail_dt = 1.0 / (f_vis * max(1.0, cfg.trail_phase_divisor))
        trails = int(cfg.trails * (0.5 + 0.5 * energy))
        for i in range(trails, 0, -1):
            t_hist = t - i * trail_dt
            if t_hist < string.vibration.t0:
                continue
            pts = curve_points(cfg, string.vibration, string.p0, string.p1, t_hist,
                               segments=max(24, cfg.segments))
            alpha = float(cfg.trail_min_alpha + (1.0 - cfg.trail_min_alpha) * energy * (1.0 - i / (trails + 1)))
            cv2.polylines(glow_outer, [self._poly_glow(pts)], False,
                          self._glow_color(color, 0.75 * alpha), max(1, 2), cv2.LINE_AA)

        # --- core: dark support under the main line, then every line ----------
        main_poly = self._poly(main.points)
        support = max(1, cfg.core_thickness + cfg.contrast_outline)
        cv2.polylines(canvas, [main_poly], False, (0, 0, 0), support, cv2.LINE_AA)
        for idx, line in enumerate(lines):
            poly = self._poly(line.points)
            thickness = max(1, int(round(cfg.core_thickness * (0.6 + 0.6 * line.alpha))))
            draw_color = line.color
            if idx > 0 and line.alpha < 0.7:
                draw_color = _scale_color(line.color, 0.55 + 0.45 * line.alpha)
            for i0, i1, seg_t in self._taper(len(line.points) - 1, thickness, cfg.taper_power):
                chunk = poly[i0 : i1 + 1]
                if len(chunk) >= 2:
                    cv2.polylines(canvas, [chunk], False, draw_color, seg_t, cv2.LINE_AA)

        if energy > 0.7:  # bright core highlight mid-string on a hard pluck
            hot = main_poly[int(len(main_poly) * 0.3) : int(len(main_poly) * 0.7)]
            if len(hot) >= 2:
                cv2.polylines(canvas, [hot], False, (255, 255, 255), 1, cv2.LINE_AA)

        self._mark_dirty(self._rect_for(main.points, 3 * cfg.glow_sigma_outer + 10))
        self._draw_endpoints(canvas, string, lit=energy)

    def _draw_endpoints(self, canvas, string: VString, lit: float) -> None:
        radius = self.cfg.render.endpoint_radius
        for point, occupied in (
            (string.p0, (string.id, 0) in self._occ),
            (string.p1, (string.id, 1) in self._occ),
        ):
            px = self._px(point)
            cv2.circle(canvas, px, radius, (0, 0, 0), -1, cv2.LINE_AA)
            fill = string.color if lit > 0.0 else _scale_color(string.color, 0.85)
            cv2.circle(canvas, px, max(2, radius - 3), fill, -1, cv2.LINE_AA)
            if occupied:
                cv2.circle(canvas, px, radius + 4, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_pending(self, canvas, engine: StringEngine) -> None:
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
                self._text(canvas, f"{hand.hand_id} LOST", (px[0] + 8, px[1]), GAUGE_COLORS["LOST"], 0.5,
                           panel=True)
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

        thumb = landmarks[THUMB_TIP]
        index = landmarks[INDEX_TIP]
        state = hand.gauge_state
        gauge_color = GAUGE_COLORS.get(state, (200, 200, 200))
        if not self.show_skeleton:
            for point in (thumb, index):
                cv2.circle(canvas, self._px(point), 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(canvas, self._px(point), 5, color, -1, cv2.LINE_AA)

        if hand.gauge_state != "INVALID":
            self._draw_gauge(canvas, thumb, index, gauge_color, hand)

        pointer = self._px(index)
        cv2.circle(canvas, pointer, self.cfg.render.fingertip_radius + 4, gauge_color, 1, cv2.LINE_AA)

        if debug:
            self._draw_debug_hand(canvas, hand, gauge_color)
        else:
            label = self._px(0.5 * (thumb + index))
            self._text(canvas, state, (label[0] + 12, label[1] - 10), gauge_color, 0.42, panel=True)

    def _draw_gauge(self, canvas, thumb, index, color, hand: HandInput) -> None:
        """Dashed thumb→index measurement guide (R04 §3.2), never a solid string."""
        a = np.array(self._px(thumb), dtype=np.float64)
        b = np.array(self._px(index), dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        scale = self.transform.out_w / 1280.0
        total = length
        dash = max(2.0, 4.0 * scale)
        gap = max(2.0, 4.0 * scale)
        if total < dash * 1.5:  # tips essentially together: a single short mark
            cv2.line(canvas, self._px(thumb), self._px(index), color, 1, cv2.LINE_AA)
            return
        steps = int(np.clip(total / max(1.0, dash + gap), 1, 64))
        for i in range(steps):
            t0 = i * (dash + gap) / total
            t1 = min(1.0, (i * (dash + gap) + dash) / total)
            if t1 <= t0:
                break
            p0 = tuple(np.rint(a + (b - a) * t0).astype(int))
            p1 = tuple(np.rint(a + (b - a) * t1).astype(int))
            cv2.line(canvas, p0, p1, color, 1, cv2.LINE_AA)

    def _text(self, canvas, text, pos, color, scale: float, panel: bool = False) -> None:
        """Thin text; contrast comes from a small translucent panel, not a thick
        outline (``thickness=2`` on putText costs ~1.2 ms per long line here)."""
        x, y = int(pos[0]), int(pos[1])
        if panel:
            size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            x0, y0 = max(0, x - 3), max(0, y - size[1] - 3)
            x1, y1 = min(canvas.shape[1], x + size[0] + 3), min(canvas.shape[0], y + 4)
            if x1 > x0 and y1 > y0:
                roi = canvas[y0:y1, x0:x1]
                roi[:] = (roi.astype(np.uint16) * 45 // 100).astype(np.uint8)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def _draw_debug_hand(self, canvas, hand: HandInput, gauge_color) -> None:
        landmarks = hand.landmarks
        for idx in FINGERTIPS + PALM_JOINTS:
            px = self._px(landmarks[idx])
            self._text(canvas, str(idx), (px[0] + 5, px[1] - 5), (255, 255, 255), 0.33, panel=True)

        filtered = "-" if hand.pinch_ratio is None else f"{hand.pinch_ratio:.2f}"
        raw = "-" if hand.pinch_raw is None else f"{hand.pinch_raw:.2f}"
        r2d = "-" if hand.ratio_2d is None else f"{hand.ratio_2d:.2f}"
        r3d = "-" if hand.ratio_3d is None else f"{hand.ratio_3d:.2f}"
        strength = "-" if hand.pinch_strength is None else f"{hand.pinch_strength:.2f}"
        strength_s = "-" if hand.pinch_strength_smoothed is None else f"{hand.pinch_strength_smoothed:.2f}"
        lines = [
            f"{hand.hand_id} {hand.gauge_state} phase={hand.pinch_phase}",
            f"strength {strength} (ema {strength_s})  ratio {filtered} raw {raw}",
            f"2d {r2d} 3d {r3d} [{hand.pinch_space}]",
            f"palm {hand.palm_scale or 0:.3f}/{hand.palm_scale_3d or 0:.3f} "
            f"evid {hand.evidence}/{hand.evidence_window}",
            f"valid {int(hand.measurement_valid)} {hand.invalid_reason} "
            f"tip {np.linalg.norm(hand.velocity):4.2f} u/s",
        ]
        anchor = self._px(landmarks[0])
        x = int(min(max(8, anchor[0] - 60), canvas.shape[1] - 340))
        y = int(max(80, anchor[1] - 100))
        for i, text in enumerate(lines):
            self._text(canvas, text, (x, y + i * 15), gauge_color, 0.4, panel=True)
        if hand.pinch_strength_smoothed is not None:  # continuous strength bar
            bar_w, bar_h = 90, 5
            by = y + len(lines) * 15 + 2
            cv2.rectangle(canvas, (x, by), (x + bar_w, by + bar_h), (0, 0, 0), -1)
            fill = int(bar_w * hand.pinch_strength_smoothed)
            cv2.rectangle(canvas, (x, by), (x + fill, by + bar_h), gauge_color, -1)
            cv2.rectangle(canvas, (x, by), (x + bar_w, by + bar_h), (255, 255, 255), 1)

    # ------------------------------------------------------------------- hud
    def _draw_hud(self, canvas, engine: StringEngine, hands: Sequence[HandInput], stats: dict) -> None:
        scale = self.cfg.render.hud_scale
        mode = f"{self.line_mode} line"
        lines = [
            f"FPS cam {stats.get('fps_camera', 0):5.1f}  track {stats.get('fps_track', 0):5.1f}  "
            f"infer {stats.get('infer_ms', 0):5.1f} ms  frame {stats.get('frame_ms', 0):5.1f} ms  "
            f"render {stats.get('render_ms', 0):4.1f} ms",
            f"strings {len(engine.strings):2d}  plucks {engine.pluck_count:4d}  "
            f"voices {stats.get('voices', 0):2d} (steal {stats.get('voice_steals', 0)})  "
            f"audio {stats.get('audio_mode', '?')}",
            f"mode {mode}  glow {'strong' if self.strong_glow else 'weak'}  "
            f"skeleton {'on' if self.show_skeleton else 'off'}  debug {'on' if self.show_debug else 'off'}",
        ]
        for hand in hands:
            state = "LOST" if hand.lost else hand.state.value
            lines.append(
                f"{hand.hand_id}: {state:7s} {hand.gauge_state:8s} strength "
                f"{'-' if hand.pinch_strength_smoothed is None else f'{hand.pinch_strength_smoothed:4.2f}'} "
                f"ratio {'-' if hand.pinch_ratio is None else f'{hand.pinch_ratio:4.2f}'} "
                f"evid {hand.evidence}/{hand.evidence_window} "
                f"{'' if hand.measurement_valid else '[' + hand.invalid_reason + ']'}"
            )
        y = 20
        for i, text in enumerate(lines):
            self._text(canvas, text, (10, y), (120, 255, 120) if i == 0 else (255, 255, 255), scale)
            y += int(38 * scale)
        help_text = ("F fullscreen | 1/3/5 lines | G glow | D debug | H skeleton | "
                     "C clear | Z undo | M mute | ESC quit")
        self._text(canvas, help_text, (10, canvas.shape[0] - 12), (220, 220, 220), scale * 0.9)
