"""Convert the Kaggle Google ISLR dataset ("asl-signs") to the Letstalk format.

Download first (needs a Kaggle account and accepting the competition rules):

    kaggle competitions download -c asl-signs -p data/raw/asl-signs

Then:

    python -m letstalk.data.prepare_islr --src data/raw/asl-signs --out data/islr
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from letstalk import landmarks as lm


def load_parquet(path: str | Path) -> np.ndarray:
    """Read one ISLR parquet file into (T, 543, 3) float32 with NaN for missing."""
    df = pd.read_parquet(path, columns=["x", "y", "z"])
    data = df.to_numpy(dtype=np.float32)
    n_frames = len(data) // lm.N_LANDMARKS
    if n_frames * lm.N_LANDMARKS != len(data):
        raise ValueError(f"{path}: {len(data)} rows is not a multiple of {lm.N_LANDMARKS}")
    return data.reshape(n_frames, lm.N_LANDMARKS, 3)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder with train.csv and train_landmark_files/")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None, help="only convert the first N clips (for quick tests)")
    args = ap.parse_args(argv)

    meta = pd.read_csv(args.src / "train.csv")
    if args.limit:
        meta = meta.head(args.limit)
    label_map = json.loads((args.src / "sign_to_prediction_index_map.json").read_text())

    out_dir = args.out / "landmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in tqdm(meta.itertuples(), total=len(meta), desc="ISLR"):
        rel = Path("landmarks") / f"{r.participant_id}_{r.sequence_id}.npy"
        target = args.out / rel
        if not target.exists():
            np.save(target, load_parquet(args.src / r.path))
        rows.append({"path": rel.as_posix(), "sign": r.sign, "signer": str(r.participant_id)})

    pd.DataFrame(rows).to_csv(args.out / "index.csv", index=False)
    (args.out / "labels.json").write_text(json.dumps(label_map, indent=1), encoding="utf-8")
    print(f"wrote {len(rows)} clips, {len(label_map)} signs -> {args.out}")


if __name__ == "__main__":
    main()
