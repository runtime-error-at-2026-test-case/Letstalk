"""Convert 100 words of BdSLW401 (401 Bangla signs, 18 signers) to the packed dataset format.

One clip per file, named by word, signer, view and take, below the authors' own split folders::

    Front/train/W203S13F_09.mp4       word 203, signer 13, front view, take 9
    Lateral/test/W001S04L_01.mp4

    python -m letstalk.data.prepare_bdslw401 --src /kaggle/input/bdslw401 --out data/bdslw401 --workers 4

The names come from the authors' code (github.com/hasanssl/RQE). The 100 words are the 60 of BdSLW60, with the
same labels, plus 40 more. Only the front view is used by default, because a webcam sees the signer from the front.

The authors' ``val`` folder holds takes of people who are also in ``train``. To measure new people only, the split
here goes by signer instead: S04 and S08 are the test set (as in the paper), S05 picks the best epoch.

Work is saved every ``--shard-size`` clips. ``--max-minutes`` stops cleanly between two shards; run the same
command again to continue. The dataset is CC BY-NC-ND 4.0: don't publish the extracted data.
"""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from letstalk import landmarks as lm
from letstalk.data import extract_videos as ev
from letstalk.data.packed import is_packed, write_packed
from letstalk.data.prepare_bdslw60 import WORDS as WORDS_60
from letstalk.extractor import DEFAULT_MODEL, HolisticExtractor, ensure_model, extract_video

NAME = re.compile(r"W(\d{3})(S\d{2})([FL])_(\d+)")
TEST_SIGNERS = {"S04", "S08"}
VAL_SIGNERS = {"S05"}

# Bangla spelling written for this project from the romanised and English columns of the authors' word list
# ("bdsl words-complete.pdf" on the dataset page), whose Bangla column was too small to read letter by letter.
WORDS = {
    **WORDS_60,
    13: "স্ত্রী", 14: "ফুফা", 15: "ফুফু", 16: "জামাই", 17: "খালা", 18: "খালু", 21: "মামা", 22: "মামি", 23: "ননদ",
    24: "পরিবার", 25: "পুত্র", 26: "শাশুড়ি", 27: "শ্বশুর", 29: "ভাবি", 30: "ভাগ্নে", 31: "ভাগ্নি", 32: "ভায়রা",
    33: "ভালো", 34: "ভাস্তে", 35: "ভাস্তি", 36: "ভাসুর", 51: "ডিম", 52: "দুধ", 53: "ফিডার", 54: "ফল",
    55: "ফলের রস", 56: "গাজর", 57: "গুড়", 58: "আইসক্রিম", 59: "ঝাল", 60: "কালোজাম", 61: "খাবার", 62: "খেজুর",
    63: "কলা", 64: "কমলা", 65: "লেবু", 66: "লিচু", 67: "লবণ", 68: "মাছ", 69: "মাংস",
}


class Clip(NamedTuple):
    word: int
    signer: str  # "S04"
    view: str  # "F" or "L"
    take: int
    video: Path


class Paused(Exception):
    pass


def find_clips(src: Path, views: str) -> list[Clip]:
    clips, other = {}, 0
    for path in src.rglob("*.mp4"):
        m = NAME.fullmatch(path.stem)
        if m is None:
            other += 1
        elif int(m[1]) in WORDS and m[3] in views:
            clips[path.stem] = Clip(int(m[1]), m[2], m[3], int(m[4]), path)
    print(f"{len(clips)} clips of {len({c.word for c in clips.values()})} words, {other} other file names", flush=True)
    if not clips:
        raise SystemExit(f"no videos named like W001S01F_01.mp4 under {src}. Is this the BdSLW401 dataset?")
    missing = (TEST_SIGNERS | VAL_SIGNERS) - {c.signer for c in clips.values()}
    if missing:
        raise SystemExit(f"no clips of {', '.join(sorted(missing))}, who are needed for testing")
    return sorted(clips.values())


def _extract(i: int) -> np.ndarray:
    """One clip in a worker process. An unreadable video becomes an empty clip, which is left out at the end."""
    try:
        return ev._extract_one(i)
    except OSError:
        return np.zeros((0, lm.N_SELECTED, 2), np.float32)


def _drop_empty(out: Path) -> int:
    index = pd.read_csv(out / "index.csv", dtype={"signer": str})
    good = index[index["length"] > 0]
    good.to_csv(out / "index.csv", index=False, encoding="utf-8")
    return len(index) - len(good)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder that contains Front/ and Lateral/")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--view", choices=["front", "lateral", "both"], default="front")
    ap.add_argument("--workers", type=int, default=1, help="parallel MediaPipe processes")
    ap.add_argument("--limit", type=int, default=None, help="only the first N clips (quick check; use another --out)")
    ap.add_argument("--shard-size", type=int, default=200, help="clips per saved piece of work")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop cleanly after this long; run again to continue")
    args = ap.parse_args(argv)

    start = time.time()
    if is_packed(args.out):
        print(f"{args.out} is already complete")
        return
    clips = find_clips(args.src, {"front": "F", "lateral": "L", "both": "FL"}[args.view])[: args.limit]
    present = sorted({c.word for c in clips})
    split = ["test" if c.signer in TEST_SIGNERS else "val" if c.signer in VAL_SIGNERS else "train" for c in clips]
    if HolisticExtractor.__module__ == "letstalk.extractor":
        ensure_model(DEFAULT_MODEL)  # once here, so the workers don't all download it

    init = ([c.video for c in clips], HolisticExtractor, extract_video, 1)
    pool_cls = ProcessPoolExecutor if args.workers > 1 else ThreadPoolExecutor  # one worker needs no new process
    with pool_cls(args.workers, initializer=ev._init_worker, initargs=init) as pool:
        shards_done = 0

        def extract_shard(fn, indices):  # called by write_packed once per unfinished shard
            nonlocal shards_done
            if shards_done and args.max_minutes is not None and time.time() - start >= args.max_minutes * 60:
                raise Paused
            shards_done += 1
            return pool.map(fn, indices)

        try:
            write_packed(args.out, [(WORDS[c.word], c.signer) for c in clips], _extract,
                         {WORDS[w]: i for i, w in enumerate(present)}, shard_size=args.shard_size, desc="clips",
                         map_fn=extract_shard,
                         columns={"split": split, "view": [c.view for c in clips], "word_id": [f"W{c.word:03d}" for c in clips]})
        except Paused:
            print("PAUSED: run the same command again to continue.")
            return
    print(f"{len(present)} signs, {len({c.signer for c in clips})} signers, clips per split {dict(Counter(split))}, "
          f"{_drop_empty(args.out)} unreadable videos left out")
    print(f"took {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
