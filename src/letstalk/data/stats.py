"""Clip-length report for a prepared dataset, used to choose ``--seq-len``.

    python -m letstalk.data.stats --data data/islr

``preprocess`` drops frames in which no hand was detected and then stretches or
compresses what is left to exactly ``seq_len`` steps. So the length that
matters is the number of **frames with a hand**, not the raw clip length:

* a clip with fewer hand frames than ``seq_len`` is interpolated up (no
  information is lost, the model just does a little more work);
* a clip with more is compressed, which can blur fast hand-shape changes.

The suggested ``seq_len`` is the 90th percentile of hand-frame counts, rounded
up to a multiple of 16 and kept within 32-128, so 9 in 10 clips lose no frames.

Frame rate is not reported: ISLR is expected to keep only a frame counter, no
timestamps (``prepare_islr`` prints the real column names to confirm).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from letstalk import landmarks as lm
from letstalk.data.dataset import load_index
from letstalk.data.packed import FRAMES_FILE, is_packed

PERCENTILES = (5, 25, 50, 75, 90, 95, 99)


def hand_frame_counts(root: Path, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Raw length and number of frames with at least one hand, per clip."""
    root = Path(root)
    if is_packed(root):
        frames = np.load(root / FRAMES_FILE, mmap_mode="r")
        # In the packed layout the first 2 * 21 points are the left and right hand.
        has_hand = ~np.isnan(frames[:, : 2 * lm.N_HAND, 0]).all(axis=1)
        csum = np.concatenate([[0], np.cumsum(has_hand, dtype=np.int64)])
        starts = df["start"].to_numpy(np.int64)
        lengths = df["length"].to_numpy(np.int64)
        return lengths, csum[starts + lengths] - csum[starts]
    raw, hands = [], []
    hand_idx = np.concatenate([lm.LEFT_HAND, lm.RIGHT_HAND])
    for rel in df["path"]:
        clip = np.load(root / rel, mmap_mode="r")
        raw.append(len(clip))
        hands.append(int((~np.isnan(clip[:, hand_idx, 0]).all(axis=1)).sum()))
    return np.array(raw, np.int64), np.array(hands, np.int64)


def suggest_seq_len(hand_frames: np.ndarray, pct: float = 90, lo: int = 32, hi: int = 128) -> int:
    if len(hand_frames) == 0:
        return lo
    target = float(np.percentile(hand_frames, pct))
    return int(min(hi, max(lo, 16 * int(np.ceil(target / 16)))))


def report(root: str | Path) -> dict:
    root = Path(root)
    df, labels = load_index(root)
    raw, hands = hand_frame_counts(root, df)
    per_sign = df.groupby("sign").size()
    per_signer = df.groupby("signer").size()
    return {
        "clips": int(len(df)),
        "signs": int(len(labels)),
        "signers": int(df["signer"].nunique()),
        "clips_per_sign": {"min": int(per_sign.min()), "median": float(per_sign.median()), "max": int(per_sign.max())},
        "clips_per_signer": {"min": int(per_signer.min()), "median": float(per_signer.median()),
                             "max": int(per_signer.max())},
        "raw_frames": {f"p{p}": float(np.percentile(raw, p)) for p in PERCENTILES} | {"max": int(raw.max())},
        "hand_frames": {f"p{p}": float(np.percentile(hands, p)) for p in PERCENTILES} | {"max": int(hands.max())},
        "no_hand_clips": int((hands == 0).sum()),
        "under_8_hand_frames": int((hands < 8).sum()),
        "suggested_seq_len": suggest_seq_len(hands),
    }


def format_report(r: dict) -> str:
    def row(name: str, d: dict) -> str:
        return f"{name:<12}" + " ".join(f"{k}={v:g}" for k, v in d.items())

    return "\n".join([
        f"{r['clips']} clips, {r['signs']} signs, {r['signers']} signers",
        row("per sign", r["clips_per_sign"]),
        row("per signer", r["clips_per_signer"]),
        row("raw frames", r["raw_frames"]),
        row("hand frames", r["hand_frames"]),
        f"clips with no hand: {r['no_hand_clips']}, with < 8 hand frames: {r['under_8_hand_frames']}",
        f"suggested --seq-len {r['suggested_seq_len']} (p90 of hand frames, multiple of 16, 32-128)",
    ])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--json", type=Path, default=None, help="also write the report as JSON")
    args = ap.parse_args(argv)
    r = report(args.data)
    print(format_report(r))
    if args.json:
        args.json.write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
