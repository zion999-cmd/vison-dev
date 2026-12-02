"""MediaPipe Hand Landmarker wrapper (Tasks API, VIDEO mode, CPU).

The image handed to the model is the *mirrored* canvas, i.e. the same selfie
preview the user sees. MediaPipe documents handedness for selfie/mirrored
input, so with this single-mirror policy the returned ``Left``/``Right`` label
matches the user's real hand — and landmarks are already in display space, so
nothing downstream mirrors again.

VIDEO mode requires strictly increasing integer millisecond timestamps; they
are produced here and never reused, even if the wall clock stalls or repeats.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import AppConfig

# Landmark indices used by the lab.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9


@dataclass(frozen=True)
class HandObservation:
    """One detected hand, in canvas-normalised coordinates."""

    label: str  # "Left" / "Right" (real hand, given mirrored input)
    score: float
    landmarks_norm: np.ndarray  # (21, 2) in [0, 1] canvas space
    world_landmarks: np.ndarray | None = None  # (21, 3) metres, model's 3D estimate


class HandTracker:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        model_path = cfg.resolve(cfg.tracker.model_path)
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"hand landmarker model missing: {model_path}\n"
                "run: python scripts/fetch_model.py"
            )
        self._model_path = model_path
        self._landmarker = None
        self._last_ts_ms = -1
        self.inference_ms = 0.0
        self.num_inferences = 0
        self.rejected = 0

    def _build(self) -> None:
        import mediapipe as mp  # local import: keeps unit tests dependency-light
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        base = mp_python.BaseOptions(model_asset_path=str(self._model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=int(self.cfg.tracker.num_hands),
            min_hand_detection_confidence=float(self.cfg.tracker.min_hand_detection_confidence),
            min_hand_presence_confidence=float(self.cfg.tracker.min_hand_presence_confidence),
            min_tracking_confidence=float(self.cfg.tracker.min_tracking_confidence),
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mp = mp

    def process(self, canvas_bgr: np.ndarray, timestamp_s: float) -> list[HandObservation]:
        """Run one VIDEO-mode inference and return observations in canvas space."""
        if self._landmarker is None:
            self._build()
        mp = self._mp
        rgb = np.ascontiguousarray(canvas_bgr[:, :, ::-1])
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts_ms = int(round(timestamp_s * 1000.0))
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(image, ts_ms)

        observations: list[HandObservation] = []
        for idx, hand in enumerate(result.hand_landmarks or []):
            label = "Unknown"
            score = 0.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                category = result.handedness[idx][0]
                label = category.category_name or "Unknown"
                score = float(category.score or 0.0)
            if score < self.cfg.tracker.min_detection_score:
                self.rejected += 1
                continue
            pts = np.array([[lm.x, lm.y] for lm in hand], dtype=float)
            world = None
            if result.hand_world_landmarks and idx < len(result.hand_world_landmarks):
                world = np.array(
                    [[p.x, p.y, p.z] for p in result.hand_world_landmarks[idx]], dtype=float
                )
            observations.append(
                HandObservation(label=label, score=score, landmarks_norm=pts, world_landmarks=world)
            )
        return observations

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
