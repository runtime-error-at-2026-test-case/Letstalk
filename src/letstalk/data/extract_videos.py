"""Extract landmarks from a folder of sign videos (BdSLW60, BdSLW401, own recordings).

Expected layout: one sub-folder per sign, videos inside::

    data/raw/bdslw60/
        আমি/ U1W1_001.mp4 ...
        তুমি/ ...

    python -m letstalk.data.extract_videos --src data/raw/bdslw60 --out data/bdslw60 \
        --signer-regex "^(U\\d+)"

``--signer-regex`` pulls the signer id out of the file name (first group) so
training can hold out whole signers. Without it, all clips get signer "unknown"
and a random split is used.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from letstalk.extractor import HolisticExtractor, extract_video

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def find_videos(src: Path) -> list[tuple[str, Path]]:
    items = []
    for sign_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for v in sorted(sign_dir.rglob("*")):
            if v.suffix.lower() in VIDEO_EXT:
                items.append((sign_dir.name, v))
    return items


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--signer-regex", default=None)
    ap.add_argument("--every-nth", type=int, default=1, help="keep every Nth frame (2 halves 60fps video)")
    args = ap.parse_args(argv)

    videos = find_videos(args.src)
    if not videos:
        raise SystemExit(f"no videos found under {args.src}/<sign>/")
    signs = sorted({s for s, _ in videos})
    pattern = re.compile(args.signer_regex) if args.signer_regex else None

    (args.out / "landmarks").mkdir(parents=True, exist_ok=True)
    rows = []
    with HolisticExtractor() as ext:
        for i, (sign, video) in enumerate(tqdm(videos, desc="videos")):
            rel = Path("landmarks") / f"{i:06d}.npy"
            target = args.out / rel
            if not target.exists():
                np.save(target, extract_video(video, ext, args.every_nth))
            m = pattern.search(video.stem) if pattern else None
            rows.append(
                {"path": rel.as_posix(), "sign": sign, "signer": m.group(1) if m else "unknown", "source": str(video)}
            )

    pd.DataFrame(rows).to_csv(args.out / "index.csv", index=False, encoding="utf-8")
    labels = {s: i for i, s in enumerate(signs)}
    (args.out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(rows)} clips, {len(signs)} signs -> {args.out}")


if __name__ == "__main__":
    main()
