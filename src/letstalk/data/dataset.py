"""PyTorch dataset, augmentation and signer-independent splitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from letstalk.data.packed import FRAMES_FILE, is_packed
from letstalk.features import FeatureConfig, preprocess


def load_index(root: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    root = Path(root)
    labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    df = pd.read_csv(root / "index.csv", dtype={"signer": str})
    unknown = set(df["sign"]) - set(labels)
    if unknown:
        raise ValueError(f"signs missing from labels.json: {sorted(unknown)[:5]}")
    df["label"] = df["sign"].map(labels)
    return df, labels


def signer_split(df: pd.DataFrame, val_frac: float = 0.15, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split so that no signer appears in both train and validation.

    This measures how well the model works for *new people*, which is what
    matters for a real app. Falls back to a random split if there are too few
    signers. A dataset with its own ``split`` column (``letstalk.data.combine``)
    is split by that column instead; its test clips are in neither part.
    """
    if "split" in df.columns:
        return (df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "val"].reset_index(drop=True))
    rng = np.random.default_rng(seed)
    signers = np.array(sorted(df["signer"].dropna().astype(str).unique()), dtype=object)
    if len(signers) >= 4:
        signers = signers[rng.permutation(len(signers))]
        n_val = max(1, round(len(signers) * val_frac))
        val_signers = set(signers[:n_val])
        is_val = df["signer"].isin(val_signers)
    else:
        is_val = pd.Series(rng.random(len(df)) < val_frac, index=df.index)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


class Augmenter:
    """Random geometric and temporal changes applied to normalised points.

    Temporal changes mimic the live camera. Every clip is resampled to a fixed
    length afterwards, so a uniform time stretch would have no effect. Instead:

    * **subsample:** keep every 1st/2nd/3rd frame, so ~30 fps dataset clips
      also look like the 10-15 fps a laptop delivers live;
    * **trim:** cut up to ``trim`` of the clip at each end, like the live
      segmenter starting or stopping a little early or late;
    * **frame drop:** drop random frames, giving the uneven timing of a busy CPU.
    """

    def __init__(
        self,
        scale: float = 0.15,
        rotate_deg: float = 15.0,
        shift: float = 0.1,
        strides: tuple[int, ...] = (1, 2, 3),
        trim: float = 0.1,
        frame_drop: float = 0.1,
        seed: int | None = None,
    ):
        self.scale, self.rotate, self.shift = scale, np.deg2rad(rotate_deg), shift
        self.strides, self.trim, self.frame_drop = strides, trim, frame_drop
        self.rng = np.random.default_rng(seed)

    def __call__(self, pts: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        r = rng if rng is not None else self.rng
        a = r.uniform(-self.rotate, self.rotate)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
        s = r.uniform(1 - self.scale, 1 + self.scale, size=2).astype(np.float32)
        pts = (pts @ rot.T) * s + r.uniform(-self.shift, self.shift, size=2).astype(np.float32)

        # Each temporal step is skipped if it would leave fewer than 4 frames.
        stride = int(r.choice(self.strides))
        if len(pts) // stride >= 4:
            pts = pts[int(r.integers(stride)) :: stride]
        t = len(pts)
        cut = int(t * self.trim)
        if cut and t - 2 * cut >= 4:
            pts = pts[int(r.integers(cut + 1)) : t - int(r.integers(cut + 1))]
        keep = r.random(len(pts)) >= self.frame_drop
        if keep.sum() >= 4:
            pts = pts[keep]
        return pts.astype(np.float32)


class LandmarkDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        df: pd.DataFrame,
        cfg: FeatureConfig = FeatureConfig(),
        train: bool = False,
        flip_prob: float = 0.5,
    ):
        self.root = Path(root)
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.flip_prob = flip_prob
        self.augment = Augmenter() if train else None
        self.packed = is_packed(self.root)
        self._frames = None  # opened lazily, so DataLoader workers never pickle the array

    def load(self, i: int) -> np.ndarray:
        row = self.df.iloc[i]
        if self.packed:
            if self._frames is None:
                # Memory-mapped: the OS page cache is shared by train/val sets and workers.
                self._frames = np.load(self.root / FRAMES_FILE, mmap_mode="r")
            start = int(row["start"])
            return np.asarray(self._frames[start : start + int(row["length"])])
        return np.load(self.root / row["path"])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        frames = self.load(i)
        if self.train:
            # Fresh generator per sample so DataLoader workers never repeat augmentations.
            rng = np.random.default_rng()
            flip = rng.random() < self.flip_prob
            x, mask = preprocess(frames, self.cfg, flip=flip, augment=lambda p: self.augment(p, rng))
        else:
            x, mask = preprocess(frames, self.cfg)
        return torch.from_numpy(x), torch.from_numpy(mask), int(row["label"])
