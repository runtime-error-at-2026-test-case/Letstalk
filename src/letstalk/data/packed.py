"""Packed dataset format: one array file instead of one file per clip.

Google Drive (and Colab's mount of it) is very slow with tens of thousands of
small files, and the full ``(T, 543, 3)`` layout of ISLR is ~20 GB. The model
only ever uses the 59 ``SELECTED`` points and their x, y, so a packed dataset
stores just those, all clips concatenated::

    frames.npy    (total_frames, 59, 2) float32, NaN = not detected
    index.csv     sign,signer,start,length   (rows of frames.npy per clip)
    labels.json   {"hello": 0, ...}
    meta.json     format version, landmark indices kept, counts; written last,
                  so a dataset without it is incomplete

ISLR shrinks to roughly 1.5-2 GB. ``preprocess`` accepts these frames
directly, so training gives the same features as from ``.npy`` files.

Packing is done in shards that are kept until the end, so a run that is
interrupted (e.g. a Colab disconnect) continues where it stopped when the same
command is run again.

Convert an existing per-file dataset (e.g. extracted BdSLW60 videos):

    python -m letstalk.data.packed --src data/bdslw60 --out data/bdslw60_packed
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from letstalk import landmarks as lm

FRAMES_FILE = "frames.npy"
FORMAT = "letstalk-packed-v1"


META_FILE = "meta.json"  # written last: its presence means the dataset is complete


def is_packed(root: str | Path) -> bool:
    return (Path(root) / META_FILE).exists()


def to_selected(frames: np.ndarray) -> np.ndarray:
    """(T, 543, 3) -> (T, 59, 2) float32; already-selected frames pass through."""
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim == 3 and frames.shape[1] == lm.N_SELECTED:
        return frames[:, :, :2]
    return frames[:, lm.SELECTED, :2]


def write_packed(
    out: str | Path,
    items: Sequence[tuple[str, str]],
    load: Callable[[int], np.ndarray],
    labels: dict[str, int],
    shard_size: int = 5000,
    desc: str = "packing",
    map_fn: Callable = map,
    columns: dict[str, Sequence] | None = None,
) -> Path:
    """Pack ``len(items)`` clips into ``out``.

    ``items[i]`` is ``(sign, signer)`` and ``load(i)`` returns clip i's frames
    in either layout. Finished shards in ``out/shards`` are reused. ``map_fn`` may
    load clips in parallel, but must yield them in order, like ``map``.
    ``columns`` are extra per-clip columns for ``index.csv`` (e.g. ``split``).
    """
    out = Path(out)
    shard_dir = out / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (len(items) + shard_size - 1) // shard_size
    (out / META_FILE).unlink(missing_ok=True)

    # Shards from a different run (e.g. a --limit test into the same folder) must not be reused.
    plan = {"n_items": len(items), "shard_size": shard_size}
    plan_file = shard_dir / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise SystemExit(
            f"{shard_dir} holds shards of a different run ({plan_file.read_text()} vs {plan}). "
            "Delete that folder or use another --out."
        )
    plan_file.write_text(json.dumps(plan))

    with tqdm(total=len(items), desc=desc) as bar:
        for s in range(n_shards):
            path = shard_dir / f"part_{s:05d}.npz"
            lo, hi = s * shard_size, min((s + 1) * shard_size, len(items))
            if not path.exists():
                clips = [to_selected(c) for c in map_fn(load, range(lo, hi))]
                frames = np.concatenate(clips) if clips else np.zeros((0, lm.N_SELECTED, 2), np.float32)
                tmp = path.with_name(path.stem + ".tmp.npz")
                np.savez(tmp, frames=frames, lengths=np.array([len(c) for c in clips], np.int64))
                tmp.replace(path)  # only complete shards count as done
            bar.update(hi - lo)

    frames, lengths = [], []
    for s in range(n_shards):
        with np.load(shard_dir / f"part_{s:05d}.npz") as z:
            frames.append(z["frames"])
            lengths.append(z["lengths"])
    frames_all = np.concatenate(frames) if frames else np.zeros((0, lm.N_SELECTED, 2), np.float32)
    lengths_all = np.concatenate(lengths) if lengths else np.zeros(0, np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths_all)[:-1]]).astype(np.int64)

    tmp = out / (FRAMES_FILE + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, frames_all.astype(np.float32, copy=False))
    tmp.replace(out / FRAMES_FILE)
    pd.DataFrame(
        {"sign": [s for s, _ in items], "signer": [g for _, g in items], "start": starts, "length": lengths_all,
         **(columns or {})}
    ).to_csv(out / "index.csv", index=False, encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / META_FILE).write_text(
        json.dumps({"format": FORMAT, "points": lm.SELECTED.tolist(), "coords": "xy",
                    "n_clips": len(items), "n_frames": int(len(frames_all))}),
        encoding="utf-8",
    )
    shutil.rmtree(shard_dir)
    gb = frames_all.nbytes / 1e9
    print(f"packed {len(items)} clips, {len(frames_all)} frames ({gb:.2f} GB) -> {out}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="per-file dataset (index.csv with a path column)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.src / "index.csv", dtype={"signer": str})
    labels = json.loads((args.src / "labels.json").read_text(encoding="utf-8"))
    paths = df["path"].tolist()
    items = list(zip(df["sign"], df["signer"].fillna("unknown")))
    write_packed(args.out, items, lambda i: np.load(args.src / paths[i]), labels)


if __name__ == "__main__":
    main()
