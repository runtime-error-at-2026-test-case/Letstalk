"""Try live-recognition settings on dataset clips, without a webcam.

    python -m letstalk.simulate --model checkpoints/islr_cnn_transformer.pt --data data/islr \
        --rest-duration 0.2 0.5 0.8 --threshold 0.4 0.55 0.7

Each held-out clip is streamed frame by frame through the live ``SignRecognizer``,
followed by hands down, and the words it produces are compared with the true sign.
``evaluate`` scores clips that are already cut perfectly; this also counts the
mistakes made by the live segmenter (a sign cut in two, or ignored as too short).

Reported per setting:

    exact                  exactly one word came out, and it was the right one
    wrong_words_per_sign   wrong words shown, per sign
    split                  signs cut into two or more segments
    no_segment             signs that produced no segment at all

Limits: dataset clips have no timestamps, so ``--fps 30`` is an assumption, and
the signs are isolated, so this can't show two signs being merged. Check the
chosen settings with the webcam.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from letstalk import landmarks as lm
from letstalk.realtime.recognizer import Classifier, Event, RecognizerConfig, SignRecognizer


def expand(selected: np.ndarray) -> np.ndarray:
    """(T, 59, 2) packed frames -> (T, 543, 3), NaN for the points that were not kept."""
    full = np.full((len(selected), lm.N_LANDMARKS, 3), np.nan, np.float32)
    full[:, lm.SELECTED, :2] = selected
    return full


def stream(clip: np.ndarray, classify: Classifier, cfg: RecognizerConfig, fps: float = 30.0,
           stride: int = 1) -> list[Event]:
    """Events produced by one packed clip followed by hands down. ``stride`` 2 = a camera at half the rate."""
    rec = SignRecognizer(classify, cfg)
    dt = stride / fps
    frames = list(expand(clip[::stride]))
    frames += [lm.empty_frame()] * (int(np.ceil(cfg.rest_duration / dt)) + 2)
    events = (rec.update(f, i * dt) for i, f in enumerate(frames))
    return [e for e in events if e is not None]


def with_threshold(events: list[Event], threshold: float) -> list[Event]:
    """The same segments, accepted or rejected at another confidence threshold."""
    return [replace(e, word=e.candidates[0][0] if e.candidates and e.confidence >= threshold else None)
            for e in events]


def score(results: list[tuple[str, list[Event]]]) -> dict[str, float]:
    n = max(len(results), 1)
    words = [(sign, [e.word for e in events if e.word]) for sign, events in results]
    return {
        "exact": sum(w == [sign] for sign, w in words) / n,
        "wrong_words_per_sign": sum(x != sign for sign, w in words for x in w) / n,
        "split": sum(len(events) > 1 for _, events in results) / n,
        "no_segment": sum(not events for _, events in results) / n,
    }


def main(argv: list[str] | None = None) -> None:
    from letstalk.checkpoint import Predictor
    from letstalk.data import LandmarkDataset
    from letstalk.data.packed import to_selected
    from letstalk.evaluate import held_out

    d = RecognizerConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--clips", type=int, default=400, help="random held-out clips to stream")
    ap.add_argument("--fps", type=float, default=30.0, help="assumed frame rate of the dataset")
    ap.add_argument("--stride", type=int, default=2, help="2 = simulate a 15 fps camera from 30 fps clips")
    ap.add_argument("--rest-duration", type=float, nargs="+", default=[d.rest_duration])
    ap.add_argument("--still-duration", type=float, nargs="+", default=[d.still_duration])
    ap.add_argument("--min-duration", type=float, nargs="+", default=[d.min_duration])
    ap.add_argument("--max-duration", type=float, nargs="+", default=[d.max_duration])
    ap.add_argument("--threshold", type=float, nargs="+", default=[d.threshold])
    ap.add_argument("--out", type=Path, default=None, help="also write the rows as JSON")
    args = ap.parse_args(argv)

    pred = Predictor(args.model)
    df = held_out(args.data, {"train_args": pred.train_args}, pred.labels)
    df = df.sample(n=min(args.clips, len(df)), random_state=0).reset_index(drop=True)
    ds = LandmarkDataset(args.data, df)
    clips = [to_selected(ds.load(i)) for i in range(len(ds))]

    cache: dict[bytes, list[tuple[str, float]]] = {}  # settings often give the same segment

    def classify(frames: np.ndarray) -> list[tuple[str, float]]:
        key = to_selected(frames).tobytes()
        if key not in cache:
            cache[key] = pred.predict(frames)
        return cache[key]

    rows = []
    print(f"{len(clips)} held-out clips at {args.fps / args.stride:g} fps")
    print("rest  still min   max   thr  | exact  wrong/sign  split  none")
    for rest, still, lo, hi in itertools.product(args.rest_duration, args.still_duration, args.min_duration,
                                                 args.max_duration):
        cfg = RecognizerConfig(rest_duration=rest, still_duration=still, min_duration=lo, max_duration=hi)
        results = [(sign, stream(c, classify, cfg, args.fps, args.stride)) for sign, c in zip(df["sign"], clips)]
        for thr in args.threshold:
            s = score([(sign, with_threshold(ev, thr)) for sign, ev in results])
            rows.append({"rest_duration": rest, "still_duration": still, "min_duration": lo, "max_duration": hi,
                         "threshold": thr, **s})
            print(f"{rest:<5g} {still:<5g} {lo:<5g} {hi:<5g} {thr:<4g} | {s['exact']:5.1%}  "
                  f"{s['wrong_words_per_sign']:9.2f}  {s['split']:5.1%}  {s['no_segment']:5.1%}", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"clips": len(clips), "fps": args.fps, "stride": args.stride, "rows": rows},
                                       indent=1))


if __name__ == "__main__":
    main()
