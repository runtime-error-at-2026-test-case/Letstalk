"""Landmark layout shared by datasets and the live camera.

Every frame is stored as a ``(543, 3)`` float32 array in the same order as the
Google Isolated Sign Language Recognition (ISLR) dataset:

    face (468) | left_hand (21) | pose (33) | right_hand (21)

Missing parts (e.g. a hand out of view) are ``NaN``. Using one layout everywhere
means a model trained on ISLR, on BdSL videos we extract ourselves, or on
recordings from our own webcam all see identical input.
"""

from __future__ import annotations

import numpy as np

N_FACE, N_HAND, N_POSE = 468, 21, 33
FACE_START = 0
LEFT_HAND_START = FACE_START + N_FACE  # 468
POSE_START = LEFT_HAND_START + N_HAND  # 489
RIGHT_HAND_START = POSE_START + N_POSE  # 522
N_LANDMARKS = RIGHT_HAND_START + N_HAND  # 543

LEFT_HAND = np.arange(LEFT_HAND_START, LEFT_HAND_START + N_HAND)
RIGHT_HAND = np.arange(RIGHT_HAND_START, RIGHT_HAND_START + N_HAND)

# Pose: nose, shoulders, elbows, wrists (MediaPipe pose indices).
POSE_NOSE, POSE_L_SHOULDER, POSE_R_SHOULDER = 0, 11, 12
UPPER_POSE = POSE_START + np.array([0, 11, 12, 13, 14, 15, 16])

# A few face points for non-manual cues (mouth shape, brows, head position):
# nose tip, chin, mouth corners, upper/lower lip, eye corners, brows.
FACE_KEY = FACE_START + np.array([1, 152, 61, 291, 0, 17, 33, 263, 70, 300])

# Points fed to the model, in order: left hand, right hand, upper pose, face.
SELECTED = np.concatenate([LEFT_HAND, RIGHT_HAND, UPPER_POSE, FACE_KEY])
N_SELECTED = len(SELECTED)  # 59

# Positions of the hands inside SELECTED (used for mirroring and hand checks).
SEL_LEFT_HAND = np.arange(0, N_HAND)
SEL_RIGHT_HAND = np.arange(N_HAND, 2 * N_HAND)


def empty_frame() -> np.ndarray:
    """A frame where nothing was detected."""
    return np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)


def hands_visible(frame: np.ndarray) -> bool:
    """True if at least one hand was detected in a ``(543, 3)`` frame."""
    left = ~np.isnan(frame[LEFT_HAND, 0])
    right = ~np.isnan(frame[RIGHT_HAND, 0])
    return bool(left.any() or right.any())
