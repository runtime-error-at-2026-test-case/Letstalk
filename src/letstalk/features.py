"""Turn raw landmark sequences into fixed-size model input.

Pipeline (pure NumPy, used identically for training and live inference):

    (T, 543, 3) raw  ->  select 59 points (x, y)  ->  normalise to the body
    ->  drop frames with no hands  ->  resample to ``seq_len`` frames
    ->  add velocity  ->  (seq_len, 59 * 4) float32, plus a validity mask
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from letstalk import landmarks as lm

# Indices of shoulders inside SELECTED (upper pose block starts after 2 hands).
_POSE_OFFSET = 2 * lm.N_HAND
_SEL_L_SHOULDER = _POSE_OFFSET + 1
_SEL_R_SHOULDER = _POSE_OFFSET + 2


@dataclass(frozen=True)
class FeatureConfig:
    seq_len: int = 64
    drop_handless_frames: bool = True

    @property
    def n_points(self) -> int:
        return lm.N_SELECTED

    @property
    def n_features(self) -> int:
        # x, y position + x, y velocity per point
        return lm.N_SELECTED * 4

    def to_dict(self) -> dict:
        return asdict(self)


def select_points(frames: np.ndarray) -> np.ndarray:
    """(T, 543, 3) -> (T, 59, 2). The noisy z coordinate is dropped.

    Frames that are already reduced to the 59 points, ``(T, 59, 2)`` as in a
    packed dataset, are passed through.
    """
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim == 3 and frames.shape[1] == lm.N_SELECTED and frames.shape[2] in (2, 3):
        return frames[:, :, :2]
    if frames.ndim != 3 or frames.shape[1:] != (lm.N_LANDMARKS, 3):
        raise ValueError(f"expected (T, {lm.N_LANDMARKS}, 3), got {frames.shape}")
    return frames[:, lm.SELECTED, :2]


def normalize(points: np.ndarray) -> np.ndarray:
    """Centre on the mid-shoulder point and scale by shoulder width.

    This makes the features independent of where the signer stands and how
    far they are from the camera. Falls back to the sequence's own mean/std
    when shoulders are never visible. NaNs are preserved.
    """
    pts = points.astype(np.float32, copy=True)
    ls, rs = pts[:, _SEL_L_SHOULDER], pts[:, _SEL_R_SHOULDER]
    both = ~(np.isnan(ls).any(-1) | np.isnan(rs).any(-1))

    if both.any():
        centre = ((ls[both] + rs[both]) / 2).mean(0)
        scale = float(np.linalg.norm(ls[both] - rs[both], axis=-1).mean())
    elif np.isfinite(pts).any():
        flat = pts.reshape(-1, 2)
        flat = flat[np.isfinite(flat).all(-1)]
        centre, scale = flat.mean(0), float(flat.std())
    else:  # nothing detected at all
        centre, scale = np.zeros(2, np.float32), 1.0
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    if not np.all(np.isfinite(centre)):
        centre = np.zeros(2, dtype=np.float32)
    return (pts - centre) / scale


def mirror(points: np.ndarray) -> np.ndarray:
    """Flip a normalised sequence left<->right (for left-handed signers).

    Negates x and swaps the two hand blocks and the paired pose/face points.
    """
    out = points.copy()
    out[..., 0] *= -1
    perm = np.arange(lm.N_SELECTED)
    perm[lm.SEL_LEFT_HAND], perm[lm.SEL_RIGHT_HAND] = lm.SEL_RIGHT_HAND, lm.SEL_LEFT_HAND
    p = _POSE_OFFSET  # nose, Ls, Rs, Le, Re, Lw, Rw
    for a, b in [(1, 2), (3, 4), (5, 6)]:
        perm[p + a], perm[p + b] = p + b, p + a
    f = _POSE_OFFSET + 7  # nose, chin, mouthL, mouthR, lipU, lipD, eyeL, eyeR, browL, browR
    for a, b in [(2, 3), (6, 7), (8, 9)]:
        perm[f + a], perm[f + b] = f + b, f + a
    return out[:, perm]


def resample(points: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(seq_len, P, 2)`` and a boolean mask of real frames.

    Every sign is linearly interpolated to exactly ``seq_len`` steps, longer
    ones compressed and shorter ones stretched. This makes the features
    independent of frame rate: the live loop runs at ~14 fps on a laptop CPU,
    while datasets are probably ~30 fps, and with padding the same sign would
    look different. Velocity then means "movement per 1/seq_len of the sign".
    Only an empty input gives padding (mask all False).
    """
    t = len(points)
    mask = np.zeros(seq_len, dtype=bool)
    if t == 0:
        return np.zeros((seq_len, *points.shape[1:]), np.float32), mask
    if t == 1:
        mask[:] = True
        return np.repeat(points.astype(np.float32), seq_len, axis=0), mask
    pos = np.linspace(0, t - 1, seq_len)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (pos - lo)[:, None, None].astype(np.float32)
    lo_v, hi_v = points[lo], points[hi]
    # Interpolating with NaN on one side: take the non-NaN neighbour.
    lo_v = np.where(np.isnan(lo_v), hi_v, lo_v)
    hi_v = np.where(np.isnan(hi_v), lo_v, hi_v)
    mask[:] = True
    return (lo_v * (1 - w) + hi_v * w).astype(np.float32), mask


def preprocess(
    frames: np.ndarray,
    cfg: FeatureConfig = FeatureConfig(),
    *,
    flip: bool = False,
    augment=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Raw (T, 543, 3) or packed (T, 59, 2) frames -> ((seq_len, n_features) features, (seq_len,) mask).

    ``augment`` is an optional callable applied to the normalised ``(T, P, 2)``
    points (training only).
    """
    pts = normalize(select_points(frames))
    if flip:
        pts = mirror(pts)
    if augment is not None:
        pts = augment(pts)
    if cfg.drop_handless_frames:
        hand = np.concatenate([lm.SEL_LEFT_HAND, lm.SEL_RIGHT_HAND])
        has_hand = ~np.isnan(pts[:, hand, 0]).all(axis=1)
        if has_hand.any():
            pts = pts[has_hand]
    pts, mask = resample(pts, cfg.seq_len)
    vel = np.zeros_like(pts)
    vel[1:] = pts[1:] - pts[:-1]
    vel[1:][~mask[1:] | ~mask[:-1]] = 0
    feats = np.concatenate([pts, vel], axis=-1)  # (T, P, 4)
    feats = np.nan_to_num(feats, nan=0.0)
    return feats.reshape(cfg.seq_len, -1).astype(np.float32), mask
