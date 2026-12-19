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
from tqdm import tqdm

from letstalk import landmarks as lm
from letstalk.data.packed import write_packed


def load_parquet(path) -> np.ndarray:
    """Read one ISLR parquet file (path or file object) into (T, 543, 3) float32, NaN for missing."""
    df = pd.read_parquet(path, columns=["x", "y", "z"])
    data = df.to_numpy(dtype=np.float32)
    n_frames = len(data) // lm.N_LANDMARKS
    if n_frames * lm.N_LANDMARKS != len(data):
        raise ValueError(f"{path}: {len(data)} rows is not a multiple of {lm.N_LANDMARKS}")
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
