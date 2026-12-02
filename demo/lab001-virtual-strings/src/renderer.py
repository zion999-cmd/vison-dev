"""Canvas rendering: camera image + glowing strings + endpoints + fingertip marks.

Everything is drawn in world units and mapped through the single
:class:`~src.camera.ViewTransform`, so what you see is exactly the geometry the
collision test uses. Two consequences worth stating:

* the plucked-string waveform is a *displacement* of the baseline segment
  (``sin(pi*u)`` vanishes at both ends), so the drawn endpoints never move and
  the collision geometry is never animated;
* no second mirror is applied — the canvas handed in is already mirrored.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .camera import ViewTransform
from .collision import unit_normal
from .config import AppConfig
from .hand_motion import HandInput, HandState
from .hand_tracker import INDEX_TIP, THUMB_TIP
from .string_engine import StringEngine, VString

HAND_COLORS = {"L": (255, 200, 60), "R": (200, 80, 255)}
FINGERTIPS = (4, 8, 12, 16, 20)
PALM_JOINTS = (0, 5, 9, 13, 17)
HAND_SKELETON = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class Renderer:
    def __init__(self, cfg: AppConfig, transform: ViewTransform):
        self.cfg = cfg
        self.transform = transform
        self.show_hud = cfg.render.show_hud
        self.show_skeleton = cfg.render.show_skeleton

    # ------------------------------------------------------------------ util
    def _px(self, point) -> tuple[int, int]:
        return self.transform.to_pixels(point)

    def _curve_points(self, s: VString, t: float) -> np.ndarray:
        cfg = self.cfg.vibration
        n = max(2, int(cfg.segments))
        us = np.linspace(0.0, 1.0, n + 1)
        base = s.p0[None, :] + us[:, None] * (s.p1 - s.p0)[None, :]
        if s.vibration is not None and s.vibration.alive(t, cfg.epsilon):
            normal = unit_normal(s.p0, s.p1)
            offsets = np.array([s.vibration.offset(float(u), t) for u in us], dtype=float)
            base = base + normal[None, :] * offsets[:, None]
        return base

    def _stroke(self, canvas: np.ndarray, pts: np.ndarray, color, core: int, glow: int, alpha: float) -> None:
        poly = np.array([self._px(p) for p in pts], dtype=np.int32).reshape(-1, 1, 2)
        if glow > 0:
            glow_color = tuple(int(c * alpha) for c in color)
            cv2.polylines(canvas, [poly], False, glow_color, glow, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [poly], False, tuple(int(c) for c in color), core, lineType=cv2.LINE_AA)

    # ------------------------------------------------------------------ draw
    def draw(
        self,
        canvas: np.ndarray,
        engine: StringEngine,
        hands: Sequence[HandInput],
        stats: dict,
        now: float,
    ) -> np.ndarray:
        cfg = self.cfg
        out = canvas.copy() if canvas.flags.writeable is False else canvas

        # strings
        busy = engine.editing_string_ids()
        for s in engine.strings:
            pts = self._curve_points(s, now)
            color = s.color
            self._stroke(
                out,
                pts,
                color,
                cfg.render.string_thickness,
                cfg.render.glow_thickness,
                cfg.render.glow_alpha,
            )
            for end, p in enumerate((s.p0, s.p1)):
                px = self._px(p)
                occupied = (s.id, end) in engine.occ
                cv2.circle(out, px, cfg.render.endpoint_radius, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(out, px, cfg.render.endpoint_radius - 2, color, -1, cv2.LINE_AA)
                if occupied:
                    cv2.circle(out, px, cfg.render.endpoint_radius + 4, (255, 255, 255), 1, cv2.LINE_AA)
            if s.id in busy:
                mid = self._px(0.5 * (s.p0 + s.p1))
                cv2.drawMarker(out, mid, (255, 255, 255), cv2.MARKER_DIAMOND, 10, 1, cv2.LINE_AA)

        # pending creation
        if engine.pending is not None:
            pts = np.array([engine.pending.p0, engine.pending.p1])
            poly = np.array([self._px(p) for p in pts], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [poly], False, tuple(int(c) for c in engine.pending.color), 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(out, self._px(p), cfg.render.endpoint_radius + 2, engine.pending.color, 1, cv2.LINE_AA)

        # hands
        for hand in hands:
            color = HAND_COLORS.get(hand.hand_id, (255, 255, 255))
            if hand.landmarks is not None and not hand.lost:
                self._draw_landmarks(out, hand, color)
            if hand.index_tip is not None and not hand.lost:
                cv2.circle(out, self._px(hand.index_tip), cfg.render.fingertip_radius, color, -1, cv2.LINE_AA)
                cv2.circle(out, self._px(hand.index_tip), cfg.render.fingertip_radius + 2, (255, 255, 255), 1, cv2.LINE_AA)
            if hand.pinch_center is not None and not hand.lost:
                cv2.drawMarker(
                    out,
                    self._px(hand.pinch_center),
                    (255, 255, 255) if hand.pinch_active else color,
                    cv2.MARKER_CROSS,
                    12,
                    1,
                    cv2.LINE_AA,
                )
            if hand.lost:
                if hand.landmarks is not None:
                    label_pt = self._px(hand.landmarks.mean(axis=0))
                else:
                    continue
                cv2.putText(out, f"{hand.hand_id} LOST", label_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

        if self.show_hud:
            self._draw_hud(out, engine, hands, stats)
        return out

    # --------------------------------------------------------------- hands
    def _draw_landmarks(self, canvas: np.ndarray, hand: HandInput, color) -> None:
        """All 21 joints are drawn, not just the index tip.

        Fingertips (thumb/index/middle/ring/little) are larger, and the
        thumb-tip <-> index-tip segment is drawn as the *pinch gauge*: that
        distance divided by the palm scale is exactly the number the pinch
        detector uses, so it is shown next to the line. Colour tells the state:
        grey = apart, amber = inside the hysteresis band, green = pinching.
        """
        landmarks = hand.landmarks
        if self.show_skeleton:
            for a, b in HAND_SKELETON:
                cv2.line(canvas, self._px(landmarks[a]), self._px(landmarks[b]), color, 1, cv2.LINE_AA)
        for idx, point in enumerate(landmarks):
            px = self._px(point)
            if idx in FINGERTIPS:
                cv2.circle(canvas, px, 5, color, -1, cv2.LINE_AA)
                cv2.circle(canvas, px, 7, (255, 255, 255), 1, cv2.LINE_AA)
            elif idx in PALM_JOINTS:
                cv2.circle(canvas, px, 4, color, -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, px, 2, tuple(int(c * 0.8) for c in color), -1, cv2.LINE_AA)

        thumb = landmarks[THUMB_TIP]
        index = landmarks[INDEX_TIP]
        if hand.pinch_confident:
            gauge_color = (60, 255, 60)
        elif hand.pinch_active:
            gauge_color = (60, 200, 255)
        else:
            gauge_color = (200, 200, 200)
        cv2.line(canvas, self._px(thumb), self._px(index), gauge_color, 2 if hand.pinch_active else 1, cv2.LINE_AA)
        mid = 0.5 * (thumb + index)
        anchor = self._px(mid)
        text = f"{hand.pinch_ratio:.2f}"
        cv2.putText(canvas, text, (anchor[0] + 8, anchor[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (anchor[0] + 8, anchor[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, gauge_color, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------- hud
    def _draw_hud(self, canvas: np.ndarray, engine: StringEngine, hands: Sequence[HandInput], stats: dict) -> None:
        scale = self.cfg.render.hud_scale
        lines = [
            f"FPS cam {stats.get('fps_camera', 0):5.1f}  track {stats.get('fps_track', 0):5.1f}  "
            f"infer {stats.get('infer_ms', 0):5.1f} ms  frame {stats.get('frame_ms', 0):5.1f} ms",
            f"strings {len(engine.strings):2d}  plucks {engine.pluck_count:4d}  "
            f"voices {stats.get('voices', 0):2d} (steal {stats.get('voice_steals', 0)})  "
            f"audio {stats.get('audio_mode', '?')}",
            f"state {stats.get('interaction', 'IDLE')}  lost {stats.get('lost', 0)}  "
            f"identity {stats.get('identity', 0)}  hud {'on' if self.show_hud else 'off'}",
        ]
        for hand in hands:
            state = "LOST" if hand.lost else hand.state.value
            lines.append(
                f"{hand.hand_id}: {state:7s} pinch {hand.pinch_ratio:4.2f}<{self.cfg.gesture.pinch_enter:4.2f} "
                f"{'ON ' if hand.pinch_active else 'off'} "
                f"tip {np.linalg.norm(hand.velocity):5.2f} u/s "
                f"{'' if hand.valid else '[paused]'}"
            )
        y = 20
        for i, text in enumerate(lines):
            color = (255, 255, 255)
            if i == 0:
                color = (120, 255, 120)
            cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
            y += int(18 * scale / 0.5)
        help_text = "F fullscreen | D hud | H skeleton | C clear | Z undo | M mute | ESC quit"
        cv2.putText(
            canvas, help_text, (10, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.9,
            (0, 0, 0), 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, help_text, (10, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.9,
            (220, 220, 220), 1, cv2.LINE_AA,
        )
