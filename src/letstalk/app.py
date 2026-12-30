"""Letstalk real-time app.

    python app.py --model checkpoints/islr_cnn_transformer.pt
    python app.py --model checkpoints/bdslw401_cnn_transformer.pt --speak --virtual-cam
    python app.py                      # no model: landmark preview only

    python app.py --lang bn --user sudha                             # with corrections
    python app.py --lang en --user sudha --learn                     # practise signs

Keys:  q / Esc quit · c clear sentence · Backspace undo last word · s speak sentence

With --user NAME the app learns from corrections (saved in user_data/NAME/):
    1-5    the last sign was this guess        n      type another word
    b      pause and go back to an earlier sign (again: one further back)
    Space  cancel the pause                    z      undo the last correction

With --learn the app shows a word and scores how you sign it (user_data/NAME/progress.csv):
    Space  skip this word                      z      don't count the last attempt

--virtual-cam sends the captioned video to a virtual webcam, so you can pick
"OBS Virtual Camera" as the camera in Zoom / Meet / WhatsApp / Teams.
On Windows this needs OBS Studio installed (it provides the virtual camera driver).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from letstalk.camera import ThreadedCamera
from letstalk.extractor import HolisticExtractor
from letstalk.realtime.learning import Learner, Progress, learning_key, practice_words
from letstalk.realtime.overlay import Overlay
from letstalk.realtime.recognizer import RecognizerConfig, SignRecognizer
from letstalk.realtime.speech import Speaker, is_bangla


# First one that exists is used, best model first.
CHECKPOINTS = {
    "en": ["asl_all_cnn_transformer.pt", "islr_cnn_transformer.pt", "islr_lstm.pt"],
    "bn": ["bdslw401_cnn_transformer.pt", "bdslw60_cnn_transformer.pt", "bdslw60_cnn_transformer_scratch.pt"],
}


def default_checkpoint(lang: str, folder: Path = Path("checkpoints")) -> str:
    for name in CHECKPOINTS[lang]:
        if (folder / name).exists():
            return str(folder / name)
    raise SystemExit(f"no trained '{lang}' model in {folder}/ (looked for: {', '.join(CHECKPOINTS[lang])})")


def language(classes: list[str]) -> str:
    """"bn" if the model's signs are written in Bangla, else "en"."""
    return "bn" if any(map(is_bangla, classes)) else "en"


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
    ap.add_argument("--lang", choices=sorted(CHECKPOINTS), help="use the trained model for this language (instead of --model)")
    ap.add_argument("--user", help="your name: learn from your corrections")
    ap.add_argument("--user-data", type=Path, default=Path("user_data"))
    ap.add_argument("--learn", action="store_true", help="practise: sign the word shown and get a score (needs --user)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--backend", default=None, choices=["MSMF", "DSHOW", "ANY"],
                    help="camera backend (default: MSMF first, it is ~4x faster than DSHOW here)")
    ap.add_argument("--threshold", type=float, default=RecognizerConfig.threshold, help="confidence needed to accept a word")
    d = RecognizerConfig()
    ap.add_argument("--rest", type=float, default=d.rest_duration, help="seconds without hands that end a sign")
    ap.add_argument("--still", type=float, default=d.still_duration, help="seconds of still hands that end a sign")
    ap.add_argument("--min-sign", type=float, default=d.min_duration, help="ignore signs shorter than this (seconds)")
    ap.add_argument("--max-sign", type=float, default=d.max_duration, help="longest sign before a forced decision")
    ap.add_argument("--speak", action="store_true", help="read recognised words aloud")
    ap.add_argument("--voice", default=None, help="part of an installed voice name, e.g. 'Zira' (Bangla words use Google's voice)")
    ap.add_argument("--virtual-cam", action="store_true", help="output to a virtual webcam")
    ap.add_argument("--font", default=None, help="TTF/TTC font with Bangla glyphs (default: Nirmala UI)")
    ap.add_argument("--no-landmarks", action="store_true", help="hide the skeleton drawing")
    args = ap.parse_args(argv)
    if args.lang and args.model:
        ap.error("use --lang or --model, not both")
    if args.lang:
        args.model = default_checkpoint(args.lang)
    if args.user is not None:
        if not args.model:
            ap.error("--user needs --lang or --model")
        if not args.user.strip() or Path(args.user).name != args.user or args.user == "..":
            ap.error("--user must be a plain name")
    if args.learn and args.user is None:
        ap.error("--learn needs --user: your scores are saved under that name")
    return args


def recognizer_config(args) -> RecognizerConfig:
    return RecognizerConfig(min_duration=args.min_sign, max_duration=args.max_sign, rest_duration=args.rest,
                            still_duration=args.still, threshold=args.threshold)


def correction_key(key: int, corrector, ask_word) -> str | None:
    """Handle a correction key. Returns the new status line, or None if nothing happened."""
    if ord("1") <= key <= ord("5") or key == ord("n"):
        if corrector.current is None:
            return None
        label = corrector.correct(ask_word() or "") if key == ord("n") else corrector.pick(key - ord("0"))
        return f"learned: {label}   (z = undo)" if label else None
    if key == ord("b"):
        corrector.back()
        return corrector.describe()
    if key == ord(" ") and corrector.paused:
        corrector.resume()
        return "ready"
    if key == ord("z"):
        label = corrector.undo()
        return f"correction '{label}' removed" if label else "no correction to undo"
    return None


def open_virtual_camera(width: int, height: int):
    """The virtual webcam, or None with an explanation: captions on screen still work without it."""
    try:
        import pyvirtualcam

        cam = pyvirtualcam.Camera(width=width, height=height, fps=30, fmt=pyvirtualcam.PixelFormat.BGR)
    except ImportError:
        print("no virtual camera: run  .venv\\Scripts\\python -m pip install pyvirtualcam")
    except RuntimeError as e:
        print(f"no virtual camera: {e}\nInstall OBS Studio (https://obsproject.com), start it once, click 'Start Virtual "
              "Camera' then 'Stop', close it, and run this again. Until then, share the Letstalk window in the call.")
    else:
        print(f"virtual camera: choose '{cam.device}' as the camera in your call app")
        return cam
    return None


def main(argv=None) -> None:
    args = parse_args(argv)

    recognizer = corrector = learner = None
    if args.model:
        from letstalk.checkpoint import Predictor

        predictor = Predictor(args.model)
        print(f"loaded {args.model}: {len(predictor.classes)} signs {predictor.metrics}")
        if args.learn:
            # The plain model on purpose: a learner's own corrections must not decide what is right.
            words = practice_words(predictor.classes, Path("reports") / Path(args.model).stem / "per_sign.csv")
            progress = Progress(args.user_data / args.user / "progress.csv", language(predictor.classes))
            learner = Learner(predictor, progress, words, recognizer_config(args))
            print(f"learning mode: {len(words)} of {len(predictor.classes)} words, scores in {progress.path}")
        elif args.user:
            from letstalk.memory import AdaptivePredictor, CorrectionMemory
            from letstalk.realtime.corrections import Corrector, ask_word

            # One folder per language, so Bangla corrections never match English signs.
            memory = CorrectionMemory(args.user_data / args.user / language(predictor.classes), predictor.embed)
            adaptive = AdaptivePredictor(predictor, memory)
            recognizer = SignRecognizer(adaptive.predict, recognizer_config(args))
            corrector = Corrector(adaptive, recognizer)
            print(f"{args.user}: {len(memory)} corrections loaded from {memory.root}")
        else:
            recognizer = SignRecognizer(predictor.predict, recognizer_config(args))

    speaker = None
    if args.speak:
        speaker = Speaker(voice=args.voice)
        if recognizer and language(predictor.classes) == "bn":
            print("Bangla words are spoken by Google: each new word is sent to it once, then kept in speech_cache/")

    try:
        cam = ThreadedCamera(args.camera, args.width, args.height, backend=args.backend)
    except OSError as e:
        raise SystemExit(str(e)) from None
    h, w = cam.shape[:2]
    print(f"camera {args.camera}: {w}x{h} via {cam.backend}")

    vcam = open_virtual_camera(w, h) if args.virtual_cam else None

    overlay = Overlay(args.font)
    fps = FPS()
    status = "no model loaded: landmark preview" if recognizer is None else "ready, start signing"
    spoken = None  # the last practice word read aloud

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
                if learner:
                    learner.update(landmarks, t)
                    if speaker and learner.target != spoken:
                        spoken = learner.target
                        speaker.say(spoken)
                elif recognizer is not None and not (corrector and corrector.paused):
                    event = recognizer.update(landmarks, t)
                    if event is not None:
                        if corrector:
                            corrector.add(event)
                        top = ", ".join(f"{s} {p:.0%}" for s, p in event.candidates[:3])
                        status = f"» {event.word}   ({top})" if event.word else f"not sure ({top})"
                        if corrector:
                            status = corrector.describe()  # numbered guesses, for the keys 1-5
                        if event.word and speaker:
                            speaker.say(event.word)

                if not args.no_landmarks:
                    extractor.draw(frame)
                view = cv2.flip(frame, 1)  # mirror for a natural selfie view
                sentence = recognizer.sentence if recognizer else ""
                signing = recognizer.is_signing if recognizer else False
                if learner:
                    sentence, status, signing = learner.title, learner.message, learner.recognizer.is_signing
                view = overlay.draw(view, sentence, f"{status}   ·   {fps.tick():.0f} fps", signing)

                if vcam is not None:
                    vcam.send(np.ascontiguousarray(view))
                cv2.imshow("Letstalk", view)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if learner:
                    if not learning_key(key, learner) and key == ord("s") and speaker:
                        speaker.say(learner.target)
                elif recognizer is not None:
                    if key == ord("c"):
                        recognizer.clear()
                    elif key == 8:  # Backspace
                        recognizer.undo()
                    elif key == ord("s") and speaker:
                        speaker.say(recognizer.sentence)
                    elif corrector:
                        status = correction_key(key, corrector, ask_word) or status
    finally:
        cam.release()
        cv2.destroyAllWindows()
        if vcam is not None:
            vcam.close()
        if speaker is not None:
            speaker.close()
        if learner:
            print(learner.summary())


if __name__ == "__main__":
    main()
