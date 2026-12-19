"""Letstalk real-time app.

    python app.py --model checkpoints/islr_cnn_transformer.pt
    python app.py --model checkpoints/bdslw401_cnn_transformer.pt --speak --virtual-cam
    python app.py                      # no model: landmark preview only

Keys:  q / Esc quit · c clear sentence · Backspace undo last word · s speak sentence

--virtual-cam sends the captioned video to a virtual webcam, so you can pick
"OBS Virtual Camera" as the camera in Zoom / Meet / WhatsApp / Teams.
On Windows this needs OBS Studio installed (it provides the virtual camera driver).
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from letstalk.camera import ThreadedCamera
from letstalk.extractor import HolisticExtractor
from letstalk.realtime.overlay import Overlay
from letstalk.realtime.recognizer import RecognizerConfig, SignRecognizer


class FPS:
    def __init__(self, alpha: float = 0.1):
        self.alpha, self.value, self._t = alpha, 0.0, time.perf_counter()

    def tick(self) -> float:
        now = time.perf_counter()
        dt, self._t = now - self._t, now
        if dt > 0:
            self.value = (1 - self.alpha) * self.value + self.alpha / dt if self.value else 1 / dt
        return self.value


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="trained checkpoint (.pt); omit for landmark preview")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--backend", default=None, choices=["MSMF", "DSHOW", "ANY"],
                    help="camera backend (default: MSMF first, it is ~4x faster than DSHOW here)")
    ap.add_argument("--threshold", type=float, default=0.55, help="confidence needed to accept a word")
    ap.add_argument("--speak", action="store_true", help="read recognised words aloud")
    ap.add_argument("--voice", default=None, help="part of an installed voice name, e.g. 'Bangla'")
    ap.add_argument("--virtual-cam", action="store_true", help="output to a virtual webcam")
    ap.add_argument("--font", default=None, help="TTF/TTC font with Bangla glyphs (default: Nirmala UI)")
    ap.add_argument("--no-landmarks", action="store_true", help="hide the skeleton drawing")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    recognizer = None
    if args.model:
        from letstalk.checkpoint import Predictor

        predictor = Predictor(args.model)
        recognizer = SignRecognizer(predictor.predict, RecognizerConfig(threshold=args.threshold))
        print(f"loaded {args.model}: {len(predictor.classes)} signs {predictor.metrics}")

    speaker = None
    if args.speak:
        from letstalk.realtime.speech import Speaker

        speaker = Speaker(voice=args.voice)

    try:
        cam = ThreadedCamera(args.camera, args.width, args.height, backend=args.backend)
    except OSError as e:
        raise SystemExit(str(e)) from None
    h, w = cam.shape[:2]
    print(f"camera {args.camera}: {w}x{h} via {cam.backend}")

    vcam = None
    if args.virtual_cam:
        import pyvirtualcam

        vcam = pyvirtualcam.Camera(width=w, height=h, fps=30, fmt=pyvirtualcam.PixelFormat.BGR)
        print(f"virtual camera: {vcam.device}")

    overlay = Overlay(args.font)
    fps = FPS()
    status = "no model loaded: landmark preview" if recognizer is None else "ready, start signing"

    print("loading MediaPipe (takes ~15 s the first time)...")
    try:
        with HolisticExtractor() as extractor:
            print("running. Press q in the video window to quit.")
            while True:
                frame, t = cam.read()
                if frame is None:
                    print("camera stopped sending frames")
                    break
                frame = frame.copy()  # the camera thread keeps writing new frames
                # Landmarks come from the un-mirrored frame, as in the training data.
                landmarks = extractor(frame, t * 1000)
                if recognizer is not None:
                    event = recognizer.update(landmarks, t)
                    if event is not None:
                        top = ", ".join(f"{s} {p:.0%}" for s, p in event.candidates[:3])
                        status = f"» {event.word}   ({top})" if event.word else f"not sure ({top})"
                        if event.word and speaker:
                            speaker.say(event.word)

                if not args.no_landmarks:
                    extractor.draw(frame)
                view = cv2.flip(frame, 1)  # mirror for a natural selfie view
                sentence = recognizer.sentence if recognizer else ""
                signing = recognizer.is_signing if recognizer else False
                view = overlay.draw(view, sentence, f"{status}   ·   {fps.tick():.0f} fps", signing)

                if vcam is not None:
                    vcam.send(np.ascontiguousarray(view))
                cv2.imshow("Letstalk", view)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if recognizer is not None:
                    if key == ord("c"):
                        recognizer.clear()
                    elif key == 8:  # Backspace
                        recognizer.undo()
                    elif key == ord("s") and speaker:
                        speaker.say(recognizer.sentence)
    finally:
        cam.release()
        cv2.destroyAllWindows()
        if vcam is not None:
            vcam.close()
        if speaker is not None:
            speaker.close()


if __name__ == "__main__":
    main()
