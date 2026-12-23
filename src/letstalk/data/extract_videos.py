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

The output is the packed format (``letstalk.data.packed``), written in shards
of ``--shard-size`` videos: re-running after an interruption continues from the
last finished shard. ``--workers N`` runs N MediaPipe processes in parallel.
``--format files`` writes one (T, 543, 3) ``.npy`` per video.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from letstalk.data.packed import to_selected, write_packed
from letstalk.extractor import HolisticExtractor, extract_video

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def find_videos(src: Path) -> list[tuple[str, Path]]:
    items = []
    for sign_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for v in sorted(sign_dir.rglob("*")):
            if v.suffix.lower() in VIDEO_EXT:
                items.append((sign_dir.name, v))
    return items


_worker: tuple = ()  # (videos, extractor, extract function, every_nth), set once per worker process


def _init_worker(videos, extractor_cls, extract, every_nth) -> None:
    global _worker
    _worker = (videos, extractor_cls().__enter__(), extract, every_nth)


def _extract_one(i: int) -> np.ndarray:
    videos, ext, extract, every_nth = _worker
    # Reduced to the 59 points here, so little data is sent between processes.
    return to_selected(extract(videos[i], ext, every_nth))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--signer-regex", default=None)
    ap.add_argument("--every-nth", type=int, default=1, help="keep every Nth frame (2 halves 60fps video)")
    ap.add_argument("--format", choices=["packed", "files"], default="packed")
    ap.add_argument("--shard-size", type=int, default=100, help="videos per resumable shard (packed format)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel MediaPipe processes (packed format only)")
    args = ap.parse_args(argv)
    if args.workers > 1 and args.format != "packed":
        ap.error("--workers needs --format packed")

    videos = find_videos(args.src)
    if not videos:
        raise SystemExit(f"no videos found under {args.src}/<sign>/")
    signs = sorted({s for s, _ in videos})
    pattern = re.compile(args.signer_regex) if args.signer_regex else None
    labels = {s: i for i, s in enumerate(signs)}

    def signer(video: Path) -> str:
        m = pattern.search(video.stem) if pattern else None
        return m.group(1) if m else "unknown"

    if args.format == "packed":
        items = [(sign, signer(video)) for sign, video in videos]
        if args.workers > 1:
            init = ([v for _, v in videos], HolisticExtractor, extract_video, args.every_nth)
            with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=init) as pool:
                write_packed(args.out, items, _extract_one, labels, shard_size=args.shard_size, desc="videos",
                             map_fn=pool.map)
            return
        with HolisticExtractor() as ext:
            write_packed(args.out, items, lambda i: extract_video(videos[i][1], ext, args.every_nth), labels,
                         shard_size=args.shard_size, desc="videos")
        return

    (args.out / "landmarks").mkdir(parents=True, exist_ok=True)
    rows = []
    with HolisticExtractor() as ext:
        for i, (sign, video) in enumerate(tqdm(videos, desc="videos")):
            rel = Path("landmarks") / f"{i:06d}.npy"
            target = args.out / rel
            if not target.exists():
                np.save(target, extract_video(video, ext, args.every_nth))
            rows.append({"path": rel.as_posix(), "sign": sign, "signer": signer(video), "source": str(video)})

    pd.DataFrame(rows).to_csv(args.out / "index.csv", index=False, encoding="utf-8")
    (args.out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(rows)} clips, {len(signs)} signs -> {args.out}")


if __name__ == "__main__":
    main()
