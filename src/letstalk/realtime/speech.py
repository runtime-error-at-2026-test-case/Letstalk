"""Optional text-to-speech that never blocks the camera loop.

English is spoken by the voices installed in Windows. Windows has no Bangla voice, so Bangla text goes to
Google Translate's speech service through ``gTTS`` (``pip install gTTS``): **the text is sent to Google**.
Every sound is kept in ``speech_cache/``, so each word needs the internet only once. Get all words of a
model before a demo, or try some text:

    python -m letstalk.realtime.speech --model checkpoints/bdslw60_cnn_transformer.pt
    python -m letstalk.realtime.speech hello চা

If a Bengali voice is installed after all (e.g. from another company), it is used instead of Google.
"""

from __future__ import annotations

import argparse
import hashlib
import queue
import sys
import threading
from pathlib import Path
from typing import Callable, Iterable

DEFAULT_CACHE = Path("speech_cache")


def is_bangla(text: str) -> bool:
    return any("\u0980" <= ch <= "\u09ff" for ch in text)


def gtts_synth(text: str, path: Path) -> None:
    try:
        from gtts import gTTS
    except ImportError:
        raise RuntimeError("Bangla speech needs gTTS: .venv\\Scripts\\python -m pip install gTTS") from None
    gTTS(text, lang="bn", lang_check=False, timeout=10).save(str(path))


def play_file(path: Path) -> None:
    """Play an mp3 or wav file and wait until it ends (Windows only, no extra packages)."""
    import ctypes

    def mci(command: str) -> None:
        error = ctypes.windll.winmm.mciSendStringW(command, None, 0, None)
        if error:
            text = ctypes.create_unicode_buffer(256)
            ctypes.windll.winmm.mciGetErrorStringW(error, text, 256)
            raise OSError(f"cannot play {path.name}: {text.value}")

    mci(f'open "{path.resolve()}" type mpegvideo alias letstalk')
    try:
        mci("play letstalk wait")
    finally:
        mci("close letstalk")


def cached_sound(text: str, cache: Path, synth: Callable[[str, Path], None]) -> tuple[Path, bool]:
    """The sound file for ``text``, and whether it had to be made now."""
    path = cache / f"{hashlib.sha1(text.encode()).hexdigest()[:16]}.mp3"
    if path.exists():
        return path, False
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        synth(text, tmp)
        tmp.replace(path)  # only complete files count
    finally:
        tmp.unlink(missing_ok=True)
    return path, True


def prefetch(words: Iterable[str], cache: Path = DEFAULT_CACHE, synth=gtts_synth) -> int:
    """Get the sounds of all Bangla ``words`` that are not in the cache yet. Returns how many were new."""
    return sum(cached_sound(w, cache, synth)[1] for w in words if is_bangla(w))


def _windows_engine():
    import pyttsx3

    return pyttsx3.init()


class Speaker:
    """Speaks words on a background thread, each with a voice of its own language.

    ``voice`` is part of the name of the installed voice to use for English.
    """

    def __init__(self, voice: str | None = None, rate: int = 170, cache: Path = DEFAULT_CACHE,
                 engine: Callable = _windows_engine, synth=gtts_synth, play=play_file):
        self._q: queue.Queue[str | None] = queue.Queue()
        self._voice, self._rate, self._cache = voice, rate, cache
        self._make_engine, self._synth, self._play = engine, synth, play
        self._engine = self._bangla_voice = None
        self._reported: set[str] = set()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _start_engine(self) -> None:
        engine = self._make_engine()
        engine.setProperty("rate", self._rate)
        voices = engine.getProperty("voices")
        self._english_voice = engine.getProperty("voice")
        for v in voices:
            if self._voice and self._voice.lower() in (v.name or "").lower():
                self._english_voice = v.id
                break
        for v in voices:
            about = f"{v.name} {v.languages}".lower()
            if "bangla" in about or "bengali" in about or "bn-" in about:
                self._bangla_voice = v.id
                break
        self._engine = engine

    def _speak(self, text: str) -> None:
        bangla = is_bangla(text)
        if bangla and self._bangla_voice is None:
            self._play(cached_sound(text, self._cache, self._synth)[0])
        elif self._engine is not None:
            self._engine.setProperty("voice", self._bangla_voice if bangla else self._english_voice)
            self._engine.say(text)
            self._engine.runAndWait()

    def _report(self, error: Exception) -> None:
        if str(error) not in self._reported:  # once, not for every word
            self._reported.add(str(error))
            print(f"speech problem: {error}", flush=True)

    def _run(self) -> None:
        try:
            self._start_engine()
        except Exception as e:  # no Windows voices: Bangla still works
            self._report(e)
        while (text := self._q.get()) is not None:
            try:
                self._speak(text)
            except Exception as e:  # e.g. no internet: captions and later words go on
                self._report(e)

    def say(self, text: str) -> None:
        if text:
            self._q.put(text)

    def close(self) -> None:
        self._q.put(None)

    def join(self, timeout: float | None = None) -> None:
        """Wait until everything has been said (after ``close``)."""
        self._thread.join(timeout)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="words to speak now")
    ap.add_argument("--model", type=Path, help="get the sounds of all Bangla words of this checkpoint")
    ap.add_argument("--voice", help="part of an installed voice name for English")
    args = ap.parse_args(argv)
    if not args.text and not args.model:
        ap.error("give some text or --model")
    if args.model:
        from letstalk.checkpoint import Predictor

        words = [w for w in Predictor(args.model).classes if is_bangla(w)]
        try:
            new = prefetch(words)
        except Exception as e:
            sys.exit(f"{e}\nRun the same command again to continue.")
        print(f"{len(words)} Bangla words ready in {DEFAULT_CACHE}/ ({new} new)")
    if args.text:
        speaker = Speaker(voice=args.voice)
        for text in args.text:
            speaker.say(text)
        speaker.close()
        speaker.join()


if __name__ == "__main__":
    main()
