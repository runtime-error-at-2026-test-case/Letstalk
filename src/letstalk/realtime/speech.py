"""Optional text-to-speech that never blocks the camera loop."""

from __future__ import annotations

import queue
import threading


class Speaker:
    """Speaks words on a background thread using the OS voices (pyttsx3).

    For Bangla speech, install a Bengali voice in Windows
    (Settings -> Time & language -> Speech) and pass its name as ``voice``.
    """

    def __init__(self, voice: str | None = None, rate: int = 170):
        self._q: queue.Queue[str | None] = queue.Queue()
        self._voice, self._rate = voice, rate
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", self._rate)
        if self._voice:
            for v in engine.getProperty("voices"):
                if self._voice.lower() in (v.name or "").lower():
                    engine.setProperty("voice", v.id)
                    break
        while (text := self._q.get()) is not None:
            engine.say(text)
            engine.runAndWait()

    def say(self, text: str) -> None:
        if text:
            self._q.put(text)

    def close(self) -> None:
        self._q.put(None)
