"""Convert the Kaggle Google ISLR dataset ("asl-signs") to the Letstalk format.

Download first (needs a Kaggle account and accepting the competition rules):

    kaggle competitions download -c asl-signs -p data/raw

Then, straight from the zip (no need to unzip ~40 GB):

    python -m letstalk.data.prepare_islr --src data/raw/asl-signs.zip --out data/islr

``--src`` can also be the unzipped folder. The output is the packed format
(``letstalk.data.packed``, ~2 GB). ``--format files`` writes one full
(T, 543, 3) ``.npy`` per clip instead (~20 GB). Re-running an interrupted
conversion continues where it stopped.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from letstalk import landmarks as lm
from letstalk.data.packed import write_packed


EXPECTED_TYPES = np.array(
    ["face"] * lm.N_FACE + ["left_hand"] * lm.N_HAND + ["pose"] * lm.N_POSE + ["right_hand"] * lm.N_HAND
)
EXPECTED_INDEX = np.concatenate([np.arange(lm.N_FACE), np.arange(lm.N_HAND), np.arange(lm.N_POSE), np.arange(lm.N_HAND)])


def check_layout(df: pd.DataFrame, name="parquet") -> None:
    """Fail loudly if rows are not in the order ``landmarks.py`` assumes.

    The reshape to (T, 543, 3) trusts row order, so a file in another order would
    silently feed the wrong points to the model. Columns that are absent are not checked.
    """
    if "frame" in df.columns:
        frames = df["frame"].to_numpy().reshape(-1, lm.N_LANDMARKS)
        if not (frames == frames[:, :1]).all():
            raise ValueError(f"{name}: each block of {lm.N_LANDMARKS} rows must be one frame")
    first = df.iloc[: lm.N_LANDMARKS]
    if "type" in df.columns and not (first["type"].to_numpy() == EXPECTED_TYPES).all():
        raise ValueError(f"{name}: landmark types are not in the order face, left_hand, pose, right_hand")
    if "landmark_index" in df.columns and not (first["landmark_index"].to_numpy() == EXPECTED_INDEX).all():
        raise ValueError(f"{name}: landmark_index is not in ascending order within each part")


def load_parquet(path, check: bool = True) -> np.ndarray:
    """Read one ISLR parquet file (path or file object) into (T, 543, 3) float32, NaN for missing."""
    pf = pq.ParquetFile(path)
    wanted = ["frame", "type", "landmark_index", "x", "y", "z"] if check else ["x", "y", "z"]
    df = pf.read(columns=[c for c in wanted if c in pf.schema_arrow.names]).to_pandas()
    n_frames = len(df) // lm.N_LANDMARKS
    if n_frames * lm.N_LANDMARKS != len(df):
        raise ValueError(f"{path}: {len(df)} rows is not a multiple of {lm.N_LANDMARKS}")
    if check and n_frames:
        check_layout(df, str(path))
    data = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    return data.reshape(n_frames, lm.N_LANDMARKS, 3)


class IslrSource:
    """Read files from the competition zip or from an unzipped folder."""

    def __init__(self, src: Path):
        self.src = src
        self.zip = zipfile.ZipFile(src) if src.is_file() else None

    def read_bytes(self, rel: str) -> bytes:
        return self.zip.read(rel) if self.zip else (self.src / rel).read_bytes()

    def parquet(self, rel: str) -> np.ndarray:
        return load_parquet(io.BytesIO(self.read_bytes(rel)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="asl-signs.zip, or the folder with train.csv")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--format", choices=["packed", "files"], default="packed")
    ap.add_argument("--limit", type=int, default=None, help="only convert the first N clips (for quick tests)")
    args = ap.parse_args(argv)

    src = IslrSource(args.src)
    meta = pd.read_csv(io.BytesIO(src.read_bytes("train.csv")))
    if args.limit:
        meta = meta.head(args.limit)
    label_map = json.loads(src.read_bytes("sign_to_prediction_index_map.json"))
    if len(meta):
        # Shown once so the real file layout (e.g. whether there are timestamps) is on record.
        first = pq.ParquetFile(io.BytesIO(src.read_bytes(meta["path"].iloc[0])))
        print(f"parquet columns: {first.schema_arrow.names} ({first.metadata.num_rows} rows in the first clip)")

    if args.format == "packed":
        paths = meta["path"].tolist()
        items = list(zip(meta["sign"], meta["participant_id"].astype(str)))
        write_packed(args.out, items, lambda i: src.parquet(paths[i]), label_map, desc="ISLR")
        return

    out_dir = args.out / "landmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in tqdm(meta.itertuples(), total=len(meta), desc="ISLR"):
        rel = Path("landmarks") / f"{r.participant_id}_{r.sequence_id}.npy"
        target = args.out / rel
        if not target.exists():
            np.save(target, src.parquet(r.path))
        rows.append({"path": rel.as_posix(), "sign": r.sign, "signer": str(r.participant_id)})

    pd.DataFrame(rows).to_csv(args.out / "index.csv", index=False)
    (args.out / "labels.json").write_text(json.dumps(label_map, indent=1), encoding="utf-8")
    print(f"wrote {len(rows)} clips, {len(label_map)} signs -> {args.out}")


if __name__ == "__main__":
    main()
