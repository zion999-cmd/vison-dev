"""Camera capture plus the single canonical coordinate transform.

The whole pipeline uses exactly one transform, applied once per frame:

    camera frame --(center crop to display aspect)--> --(mirror)--> canvas

The canvas is simultaneously

* what is shown on screen, and
* what is fed to the hand landmarker,

so landmarks arrive already in display space. That is why mirroring is applied
exactly once and there is no second flip anywhere in the renderer.

Canvas normalised coordinates ``(x/W, y/H)`` are converted to *world units*
by :meth:`ViewTransform.to_world` (``x/W``, ``y/W``) and back with
:meth:`ViewTransform.to_pixels`. World units are width-normalised, so a resize
changes only the pixel mapping, not the geometry — no drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import CameraConfig, DisplayConfig


class Camera:
    """Thin ``cv2.VideoCapture`` wrapper (main thread only)."""

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.cap = cv2.VideoCapture(cfg.index, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():  # pragma: no cover - backend dependent
            self.cap.release()
            self.cap = cv2.VideoCapture(cfg.index)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera index {cfg.index} could not be opened")
        if cfg.width and cfg.height:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        return frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


@dataclass(frozen=True)
class ViewTransform:
    """Center-crop + mirror + resize transform, computed once per canvas size."""

    crop_x: int
    crop_y: int
    crop_w: int
    crop_h: int
    out_w: int
    out_h: int
    mirror: bool

    @property
    def aspect(self) -> float:
        return self.out_h / float(self.out_w)

    @classmethod
    def fit(cls, frame_shape: tuple[int, int, int], out_size: tuple[int, int], mirror: bool) -> "ViewTransform":
        fh, fw = frame_shape[0], frame_shape[1]
        ow, oh = out_size
        target_aspect = ow / float(oh)
        cam_aspect = fw / float(fh)
        if cam_aspect > target_aspect:  # camera wider -> crop sides
            crop_h = fh
            crop_w = int(round(fh * target_aspect))
        else:  # camera taller -> crop top/bottom
            crop_w = fw
            crop_h = int(round(fw / target_aspect))
        crop_w = max(2, min(fw, crop_w))
        crop_h = max(2, min(fh, crop_h))
        return cls(
            crop_x=(fw - crop_w) // 2,
            crop_y=(fh - crop_h) // 2,
            crop_w=crop_w,
            crop_h=crop_h,
            out_w=ow,
            out_h=oh,
            mirror=mirror,
        )

    def apply(self, frame: np.ndarray) -> np.ndarray:
        crop = frame[self.crop_y : self.crop_y + self.crop_h, self.crop_x : self.crop_x + self.crop_w]
        if self.mirror:
            crop = cv2.flip(crop, 1)
        if (crop.shape[1], crop.shape[0]) != (self.out_w, self.out_h):
            crop = cv2.resize(crop, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
        return crop

    # -- coordinate helpers -------------------------------------------------
    def to_world(self, nx: float, ny: float) -> np.ndarray:
        """Normalised canvas coords -> world units (width-normalised metric)."""
        return np.array([nx, ny * self.aspect], dtype=float)

    def to_pixels(self, point: np.ndarray) -> tuple[int, int]:
        """World units -> canvas pixel coordinates."""
        return int(round(point[0] * self.out_w)), int(round(point[1] * self.out_w))


def default_transform(cfg_display: DisplayConfig, cfg_camera: CameraConfig) -> ViewTransform:
    """Transform for headless runs (no window to query)."""
    fake_shape = (cfg_camera.height, cfg_camera.width, 3)
    out = (cfg_display.target_width, cfg_display.target_height)
    return ViewTransform.fit(fake_shape, out, cfg_camera.mirror)
