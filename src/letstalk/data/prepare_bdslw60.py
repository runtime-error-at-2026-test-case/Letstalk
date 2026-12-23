"""Convert BdSLW60 (60 Bangla signs, 18 signers) to the packed dataset format.

BdSLW60 is not one video per clip. It has one recording per signer and word,
holding several repetitions, and ``output1.json`` in each word folder says where
each repetition ("trial") starts and ends::

    BdSLW60/W9/U8W9F.mp4          signer 8, word 9
    BdSLW60/W9/output1.json       word -> signer -> hand -> file -> trials

    python -m letstalk.data.prepare_bdslw60 --src /kaggle/input/bdslw60 --out data/bdslw60 --workers 4

Frame numbers follow the authors' code (github.com/hasanssl/BdSLW60_Code): they
count from 1 and include the last frame. MediaPipe runs only on frames inside a
trial. Each finished recording is kept in ``<out>/recordings`` until the end, so
an interrupted run (or one stopped by ``--max-minutes``) continues where it was.

``index.csv`` gets a ``split`` column that ``letstalk.train`` and
``letstalk.evaluate --split test`` use: signers U4 and U8 are the test set, as in
the dataset paper, and U5 is used to pick the best epoch.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from letstalk import landmarks as lm
from letstalk.data.packed import is_packed, to_selected, write_packed
from letstalk.extractor import DEFAULT_MODEL, HolisticExtractor, ensure_model

ANNOTATION = "output1.json"
TEST_SIGNERS = {"U4", "U8"}
VAL_SIGNERS = {"U5"}
HANDS = {"RightHand", "LeftHand"}

# Bangla spelling written for this project from the romanised list in the authors' repository.
WORDS = {
    1: "বাবা", 2: "আত্মীয়", 3: "ভাই", 4: "বোন", 5: "বউ", 6: "চাচা", 7: "চাচি", 8: "দাদা", 9: "দাদি",
    10: "দায়িত্ব", 11: "দেবর", 12: "দুলাভাই", 19: "কন্যা", 20: "মা", 37: "আম", 38: "আলু", 39: "আনারস",
    40: "আঙুর", 41: "আপেল", 42: "বিস্কুট", 43: "বরই", 44: "কেক", 45: "চা", 46: "চাল", 47: "চিনি",
    48: "চিপস", 49: "চকলেট", 50: "ডাল", 91: "বোতাম", 92: "টুপি", 93: "চাদর", 94: "চিরুনি", 95: "চশমা",
    96: "চুড়ি", 97: "ক্লিপ", 98: "ক্রিম", 99: "তথ্য", 100: "দেনাদার", 111: "যমজ", 112: "জুতা",
    211: "টুথপেস্ট", 212: "টি-শার্ট", 213: "টিউবলাইট", 214: "টিভি", 215: "এসি", 216: "অ্যাপার্টমেন্ট",
    217: "অডিও ক্যাসেট", 218: "আয়না", 219: "বালতি", 220: "বালু", 351: "এইডস", 352: "বাত", 353: "ব্যান্ডেজ",
    354: "ক্যাপসুল", 355: "চিকিৎসা", 356: "চোখ ওঠা", 357: "ডেঙ্গু", 358: "ডাক্তার", 359: "দংশন", 360: "দুর্বল",
}


@dataclass(frozen=True)
class Recording:
    video: Path
    word: int
    signer: str  # "U8"
    hand: str  # "RightHand" or "LeftHand"
    trials: tuple[tuple[int, int], ...]  # (first, last) frame, counted from 1, last included


def find_recordings(src: Path) -> tuple[list[Recording], Counter]:
    """All annotated recordings under ``src``, and a count of what was skipped and why."""
    annotations = sorted(src.rglob(ANNOTATION))
    if not annotations:
        seen = ", ".join(sorted(p.name for p in src.iterdir())[:20]) if src.is_dir() else "folder does not exist"
        raise SystemExit(f"no {ANNOTATION} under {src} (found: {seen}). Is this the BdSLW60 dataset?")
    videos = {p.stem: p for p in sorted(src.rglob("*")) if p.suffix.lower() == ".mp4"}
    recordings, skipped = {}, Counter()
    for path in annotations:
        for word_code, signers in json.loads(path.read_text(encoding="utf-8")).items():
            word = int(re.fullmatch(r"W(\d+)", word_code).group(1))
            if word not in WORDS:
                raise SystemExit(f"{path}: {word_code} is not one of the 60 BdSLW60 words")
            for signer, hands in signers.items():
                signer = f"U{int(re.sub(r'[^0-9]', '', signer))}"
                for hand, files in hands.items():
                    for name, info in files.items():
                        trials = tuple((int(t["starting"]), int(t["ending"])) for _, t in
                                       sorted(info["trials"].items(), key=lambda kv: int(kv[0])))
                        good = tuple((a, b) for a, b in trials if 1 <= a <= b)
                        skipped["bad frame numbers"] += len(trials) - len(good)
                        if hand not in HANDS:
                            skipped[f"unknown hand '{hand}'"] += len(good)
                        elif name not in videos:
                            skipped["video missing"] += len(good)
                        elif good:
                            recordings[name, hand] = Recording(videos[name], word, signer, hand, good)
    found = sorted(recordings.values(), key=lambda r: (r.word, int(r.signer[1:]), r.video.stem, r.hand))
    return found, +skipped


def read_trials(rec: Recording, extractor) -> list[np.ndarray]:
    """Landmarks ``(T, 59, 2)`` of every trial. The video is decoded in order, because seeking is inexact."""
    import cv2

    wanted = {f for a, b in rec.trials for f in range(a, b + 1)}
    cap = cv2.VideoCapture(str(rec.video))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {rec.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    extractor.reset()
    points = {}
    try:
        for number in range(1, max(wanted) + 1):
            if not cap.grab():
                break  # the annotation runs past the end of the video
            if number in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    points[number] = to_selected(extractor(frame, (number - 1) * 1000.0 / fps)[None])[0]
    finally:
        cap.release()
    empty = np.zeros((0, lm.N_SELECTED, 2), np.float32)
    clips = [[points[f] for f in range(a, b + 1) if f in points] for a, b in rec.trials]
    return [np.stack(c) if c else empty for c in clips]


def _part(folder: Path, rec: Recording) -> Path:
    return folder / f"{rec.video.stem}_{rec.hand}.npz"


_extractor = None  # one per worker process


def _init_worker(extractor_cls) -> None:
    global _extractor
    _extractor = extractor_cls().__enter__()


def _convert(rec: Recording, folder: Path) -> None:
    clips = read_trials(rec, _extractor)
    target = _part(folder, rec)
    tmp = target.with_name(target.stem + ".tmp.npz")
    np.savez(tmp, trials=np.array(rec.trials), lengths=np.array([len(c) for c in clips]), frames=np.concatenate(clips))
    tmp.replace(target)  # only complete recordings count as done


def extract_all(recordings: list[Recording], folder: Path, workers: int, deadline: float | None,
                extractor_cls=HolisticExtractor) -> bool:
    """Extract what is not done yet. Returns False if the deadline came first."""
    todo = [r for r in recordings if not _part(folder, r).exists()]
    print(f"{len(recordings)} recordings, {len(recordings) - len(todo)} already done", flush=True)
    if not todo:
        return True
    pool = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(extractor_cls,))
    try:
        futures = [pool.submit(_convert, r, folder) for r in todo]
        for f in tqdm(as_completed(futures), total=len(futures), desc="recordings"):
            f.result()
            if deadline is not None and time.time() >= deadline:
                break
    finally:
        pool.shutdown(wait=True, cancel_futures=True)  # recordings in progress are finished and saved
    return all(_part(folder, r).exists() for r in recordings)


def pack(recordings: list[Recording], folder: Path, out: Path) -> None:
    clips, rows, dropped = [], [], 0
    for rec in recordings:
        with np.load(_part(folder, rec)) as z:
            if z["trials"].tolist() != [list(t) for t in rec.trials]:
                raise SystemExit(f"{_part(folder, rec)} was made from other annotations: delete it and run again")
            ends = np.cumsum(z["lengths"])
            parts = np.split(z["frames"], ends[:-1])
        for clip in parts:
            if len(clip):
                clips.append(clip)
                rows.append(rec)
            else:
                dropped += 1
    split = ["test" if r.signer in TEST_SIGNERS else "val" if r.signer in VAL_SIGNERS else "train" for r in rows]
    present = sorted({r.word for r in rows})
    write_packed(out, [(WORDS[r.word], r.signer) for r in rows], clips.__getitem__,
                 {WORDS[w]: i for i, w in enumerate(present)}, desc="packing",
                 columns={"split": split, "hand": [r.hand for r in rows], "word_id": [f"W{r.word}" for r in rows]})
    print(f"{len(present)} signs, {len({r.signer for r in rows})} signers, clips per split {dict(Counter(split))}, "
          f"{dropped} trials outside their video")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder that contains the BdSLW60 word folders")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=1, help="parallel MediaPipe processes")
    ap.add_argument("--limit", type=int, default=None, help="only the first N recordings (quick check; use another --out)")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop cleanly after this long; run again to continue")
    args = ap.parse_args(argv)

    start = time.time()
    if is_packed(args.out):
        print(f"{args.out} is already complete")
        return
    recordings, skipped = find_recordings(args.src)
    print(f"annotated trials: {sum(len(r.trials) for r in recordings)} (the paper has 9307), skipped: {dict(skipped)}")
    if not recordings:
        raise SystemExit("no usable recordings")
    recordings = recordings[: args.limit]
    folder = args.out / "recordings"
    folder.mkdir(parents=True, exist_ok=True)
    if HolisticExtractor.__module__ == "letstalk.extractor":
        ensure_model(DEFAULT_MODEL)  # once here, so the workers don't all download it
    deadline = start + args.max_minutes * 60 if args.max_minutes is not None else None
    if not extract_all(recordings, folder, args.workers, deadline, HolisticExtractor):
        done = sum(_part(folder, r).exists() for r in recordings)
        print(f"PAUSED: {done}/{len(recordings)} recordings done. Run the same command again to continue.")
        return
    pack(recordings, folder, args.out)
    shutil.rmtree(folder)
    print(f"took {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
