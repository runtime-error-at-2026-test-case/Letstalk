"""MediaPipe Holistic wrapper that produces frames in the ISLR (543, 3) layout.

Uses the MediaPipe Tasks ``HolisticLandmarker`` (MediaPipe >= 0.10.14; the old
``mp.solutions`` API was removed in MediaPipe 1.x). The model file is
downloaded once from Google's model storage into ``assets/``.
"""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path
from typing import Iterator

import numpy as np

from letstalk import landmarks as lm

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
DEFAULT_MODEL = Path(os.environ.get("LETSTALK_HOLISTIC_MODEL", Path(__file__).resolve().parents[2] / "assets" / "holistic_landmarker.task"))


def ensure_model(path: Path = DEFAULT_MODEL) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading MediaPipe holistic model -> {path}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


def _to_array(points, n: int) -> np.ndarray:
    out = np.full((n, 3), np.nan, dtype=np.float32)
    if points:
        arr = np.array([[p.x, p.y, p.z] for p in points[:n]], dtype=np.float32)
        out[: len(arr)] = arr
    return out


class HolisticExtractor:
    """Runs MediaPipe Holistic on BGR frames from one continuous stream.

    Feed frames **un-mirrored** (as the camera sees them), the same way the
    ISLR data was recorded; mirror only the image you display. Call
    :meth:`reset` between unrelated videos so tracking starts fresh.
    """

    def __init__(self, model_path: str | Path | None = None, min_confidence: float = 0.5):
        self.model_path = ensure_model(Path(model_path) if model_path else DEFAULT_MODEL)
        self.min_confidence = min_confidence
        self._landmarker = None
        self._ts = 0
        self.last_results = None
        self.reset()

    def reset(self) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        if self._landmarker is not None:
            self._landmarker.close()
        c = self.min_confidence
        options = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            min_face_detection_confidence=c,
            min_pose_detection_confidence=c,
            min_hand_landmarks_confidence=c,
        )
        self._landmarker = vision.HolisticLandmarker.create_from_options(options)
        self._ts = -1
        self.last_results = None

    def __call__(self, frame_bgr: np.ndarray, timestamp_ms: float | None = None) -> np.ndarray:
        """Landmarks for one frame.

        ``timestamp_ms`` is when the frame was captured (video time for files).
        The tracker uses real timing to smooth motion, so a camera running at
        11 fps must not be described as 30 fps. Defaults to the wall clock.
        """
        import cv2
        import mediapipe as mp

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if timestamp_ms is None:
            timestamp_ms = time.perf_counter() * 1000
        # MediaPipe VIDEO mode requires strictly increasing integer timestamps.
        self._ts = max(int(timestamp_ms), self._ts + 1)
        res = self._landmarker.detect_for_video(image, self._ts)
        self.last_results = res
        return np.concatenate(
            [
                _to_array(res.face_landmarks, lm.N_FACE),  # model gives 478 (with irises); keep 468
                _to_array(res.left_hand_landmarks, lm.N_HAND),
                _to_array(res.pose_landmarks, lm.N_POSE),
                _to_array(res.right_hand_landmarks, lm.N_HAND),
            ]
        )

    def draw(self, frame_bgr: np.ndarray) -> None:
        """Draw the last detected hands and pose onto ``frame_bgr`` in place."""
        res = self.last_results
        if res is None:
            return
        from mediapipe.tasks.python import vision

        du = vision.drawing_utils
        if res.pose_landmarks:
            du.draw_landmarks(frame_bgr, res.pose_landmarks, vision.PoseLandmarksConnections.POSE_LANDMARKS)
        for hand in (res.left_hand_landmarks, res.right_hand_landmarks):
            if hand:
                du.draw_landmarks(frame_bgr, hand, vision.HandLandmarksConnections.HAND_CONNECTIONS)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def iter_video_frames(path: str | Path, every_nth: int = 1) -> Iterator[tuple[np.ndarray, float]]:
    """Yield ``(frame, timestamp_ms)`` for every ``every_nth`` frame of a video."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % every_nth == 0:
                yield frame, i * 1000.0 / fps
            i += 1
    finally:
        cap.release()


def extract_video(path: str | Path, extractor: HolisticExtractor, every_nth: int = 1) -> np.ndarray:
    """Return (T, 543, 3) landmarks for every ``every_nth`` frame of a video."""
    extractor.reset()
    frames = [extractor(f, ts) for f, ts in iter_video_frames(path, every_nth)]
    if not frames:
        return np.zeros((0, lm.N_LANDMARKS, 3), np.float32)
    return np.stack(frames)
