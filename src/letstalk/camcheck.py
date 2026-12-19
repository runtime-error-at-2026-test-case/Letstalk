"""Camera and speed check, no window needed.

    python -m letstalk.camcheck
    python -m letstalk.camcheck --camera 1 --seconds 10

1. Measures every OpenCV camera backend (MSMF, DSHOW, ANY) on its own.
2. Runs the app's real loop (threaded camera + MediaPipe) for a few seconds
   and reports its frame rate and how often hands, body and face are seen.

Hold up both hands during step 2 to check hand detection. Run it with only
your RIGHT hand up and it should report "right hand" (the left/right slots
must match the training data).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from letstalk import landmarks as lm


def measure_backends(index: int, width: int, height: int, n_frames: int = 45) -> dict[str, float]:
    from letstalk.camera import backends, open_camera

    results = {}
    for name, _ in backends():
        try:
            t0 = time.perf_counter()
            cap, _, frame = open_camera(index, width, height, backend=name)
            opened = time.perf_counter() - t0
        except OSError:
            print(f"  {name:6s} no frames")
            continue
        for _ in range(5):  # let exposure settle
            cap.read()
        t, n = time.perf_counter(), 0
        while n < n_frames and cap.read()[0]:
            n += 1
        fps = n / (time.perf_counter() - t)
        cap.release()
        results[name] = fps
        print(f"  {name:6s} {frame.shape[1]}x{frame.shape[0]}  {fps:5.1f} fps  (opened in {opened:.1f}s, "
              f"brightness {frame.mean():.0f}/255)")
    return results


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--seconds", type=float, default=8.0, help="length of the live-loop test")
    ap.add_argument("--save", default=None, help="save the last frame (with landmarks) to this image path")
    args = ap.parse_args(argv)

    print(f"1) camera {args.camera} on each backend:")
    measure_backends(args.camera, args.width, args.height)

    from letstalk.camera import ThreadedCamera
    from letstalk.extractor import HolisticExtractor

    print("2) app loop (threaded camera + MediaPipe), loading MediaPipe...")
    t_load = time.perf_counter()
    ext = HolisticExtractor()
    print(f"   MediaPipe loaded in {time.perf_counter() - t_load:.1f}s. Hold up your hands now.")
    counts = {"left": 0, "right": 0, "body": 0, "face": 0}
    ms, n, last = [], 0, None
    with ThreadedCamera(args.camera, args.width, args.height) as cam:
        start = time.perf_counter()
        while time.perf_counter() - start < args.seconds:
            frame, t = cam.read()
            if frame is None:
                break
            t0 = time.perf_counter()
            f = ext(frame, t * 1000)
            ms.append((time.perf_counter() - t0) * 1000)
            n += 1
            counts["left"] += not np.isnan(f[lm.LEFT_HAND, 0]).all()
            counts["right"] += not np.isnan(f[lm.RIGHT_HAND, 0]).all()
            counts["body"] += not np.isnan(f[lm.POSE_START, 0])
            counts["face"] += not np.isnan(f[lm.FACE_START, 0])
            last = frame
        loop_fps = n / (time.perf_counter() - start)
        backend = cam.backend
    if n:
        arr = np.array(ms[3:] or ms)
        print(f"   loop: {loop_fps:.1f} fps via {backend} | MediaPipe {np.median(arr):.0f} ms/frame median, "
              f"p90 {np.percentile(arr, 90):.0f} ms")
        print("   seen in frames: " + ", ".join(
            f"{k} hand {v / n:.0%}" if k in ("left", "right") else f"{k} {v / n:.0%}" for k, v in counts.items()))
        print("   (hand names are the signer's own left/right, as in the ISLR training data)")
    if args.save and last is not None:
        import cv2

        ext.draw(last)
        cv2.imwrite(args.save, cv2.flip(last, 1))
        print(f"   saved {args.save}")
    ext.close()


if __name__ == "__main__":
    main()
