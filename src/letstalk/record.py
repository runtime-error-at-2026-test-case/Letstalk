"""Record your own sign clips from the webcam, in the Letstalk dataset format.

Useful for adding signs missing from public datasets, collecting Bangla signs,
and testing on your own signing.

    python -m letstalk.record --out data/my_signs --sign hello --signer sudha --count 20

For each clip: a 3-2-1 countdown, then ``--seconds`` of recording. Press q to stop.
Clips are appended to data/my_signs/index.csv and labels.json is updated, so you
can run it once per sign and then train with ``--data data/my_signs``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from letstalk.camera import ThreadedCamera
from letstalk.extractor import HolisticExtractor
from letstalk.realtime.overlay import Overlay


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sign", required=True, help="label for these clips (English or Bangla)")
    ap.add_argument("--signer", default="me")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args(argv)

    (args.out / "landmarks").mkdir(parents=True, exist_ok=True)
    index_path, labels_path = args.out / "index.csv", args.out / "labels.json"
    index = pd.read_csv(index_path, dtype=str) if index_path.exists() else pd.DataFrame(columns=["path", "sign", "signer"])
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
    labels.setdefault(args.sign, len(labels))

    try:
        cam = ThreadedCamera(args.camera)
    except OSError as e:
        raise SystemExit(str(e)) from None
    overlay = Overlay()
    print("loading MediaPipe (takes ~15 s the first time)...")
    rows = []
    try:
        with HolisticExtractor() as ext:
            for k in range(args.count):
                start = time.time()
                while (left := 3 - (time.time() - start)) > 0:  # countdown
                    frame, t = cam.read()
                    if frame is None:
                        raise SystemExit("camera stopped sending frames")
                    frame = frame.copy()
                    ext(frame, t * 1000)
                    ext.draw(frame)
                    view = overlay.draw(cv2.flip(frame, 1), f"{args.sign}  {k + 1}/{args.count}",
                                        f"get ready… {left:.0f}", False)
                    cv2.imshow("Letstalk recorder", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return
                frames, start = [], time.time()
                while time.time() - start < args.seconds:
                    frame, t = cam.read()
                    if frame is None:
                        break
                    frame = frame.copy()
                    frames.append(ext(frame, t * 1000))
                    ext.draw(frame)
                    view = overlay.draw(cv2.flip(frame, 1), f"{args.sign}  {k + 1}/{args.count}", "recording", True)
                    cv2.imshow("Letstalk recorder", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return
                rel = Path("landmarks") / f"{args.signer}_{int(time.time() * 1000)}.npy"
                np.save(args.out / rel, np.stack(frames))
                rows.append({"path": rel.as_posix(), "sign": args.sign, "signer": args.signer})
    finally:
        cam.release()
        cv2.destroyAllWindows()
        if rows:
            index = pd.concat([index, pd.DataFrame(rows)], ignore_index=True)
            index.to_csv(index_path, index=False, encoding="utf-8")
            labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"saved {len(rows)} clips of '{args.sign}' -> {args.out}")


if __name__ == "__main__":
    main()
