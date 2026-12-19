import numpy as np

from letstalk import landmarks as lm


def fake_sequence(t: int = 30, seed: int = 0, hands: bool = True, motion: float = 0.02) -> np.ndarray:
    """A plausible (T, 543, 3) sequence: body in the middle, hands moving."""
    rng = np.random.default_rng(seed)
    frames = np.full((t, lm.N_LANDMARKS, 3), np.nan, np.float32)
    base = rng.uniform(0.3, 0.7, size=(lm.N_LANDMARKS, 3)).astype(np.float32)
    # Shoulders at fixed, distinct positions.
    base[lm.POSE_START + lm.POSE_L_SHOULDER, :2] = [0.65, 0.6]
    base[lm.POSE_START + lm.POSE_R_SHOULDER, :2] = [0.35, 0.6]
    for i in range(t):
        f = base.copy()
        offset = np.array([np.sin(i / 3), np.cos(i / 3), 0], np.float32) * motion * 5
        f[lm.LEFT_HAND] += offset
        f[lm.RIGHT_HAND] -= offset
        if not hands:
            f[lm.LEFT_HAND] = np.nan
            f[lm.RIGHT_HAND] = np.nan
        frames[i] = f
    return frames
