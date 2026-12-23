"""Correcting wrong signs while the app runs.

Every classified sign is kept for a short while with its clip and its best
guesses, so the user can say what it really was. Reaching for the keyboard often
looks like another sign to the camera, so ``back()`` selects an earlier sign and
pauses recognition until the correction is made or cancelled.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from letstalk.memory import AdaptivePredictor
from letstalk.realtime.recognizer import Event, SignRecognizer


@dataclass(eq=False)
class SignRecord:
    frames: np.ndarray
    candidates: list[tuple[str, float]]
    word: str | None  # what the sentence shows for it, None = not sure


class Corrector:
    def __init__(self, predictor: AdaptivePredictor, recognizer: SignRecognizer, keep: int = 5):
        self.predictor = predictor
        self.recognizer = recognizer
        self.records: deque[SignRecord] = deque(maxlen=keep)
        self.selected = -1  # index into records, -1 = the newest
        self.paused = False
        self._undo: list[tuple[SignRecord, str | None]] = []

    @property
    def current(self) -> SignRecord | None:
        return self.records[self.selected] if self.records else None

    def add(self, event: Event) -> None:
        """Remember the sign that was just classified."""
        self.records.append(SignRecord(self.predictor.last_frames, event.candidates[:5], event.word))
        self.selected = -1

    def describe(self) -> str:
        """The selected sign's guesses with the number keys that pick them."""
        if self.current is None:
            return "no sign yet"
        # Only the first guess gets its confidence: the line has to fit a 640-pixel video.
        guesses = "  ".join(f"{i} {w}" + (f" {p:.0%}" if i == 1 else "")
                            for i, (w, p) in enumerate(self.current.candidates, 1))
        head = f"PAUSED -{-self.selected}: " if self.paused else "" if self.current.word else "? "
        return head + guesses

    def back(self) -> None:
        """Pause and select the newest sign, then one sign earlier for each further call."""
        if self.current is None:
            return
        if self.paused:
            self.selected = max(self.selected - 1, -len(self.records))
        self.paused = True

    def resume(self) -> None:
        self.paused, self.selected = False, -1
        self.recognizer.reset_segment()  # don't join movement from before and after the pause

    def pick(self, number: int) -> str | None:
        """Correct the selected sign to guess ``number`` (1-5)."""
        if self.current is None or not 1 <= number <= len(self.current.candidates):
            return None
        return self.correct(self.current.candidates[number - 1][0])

    def correct(self, label: str) -> str | None:
        """Correct the selected sign to any word, also one the model doesn't know."""
        record = self.current
        label = " ".join(label.split())
        if record is None or not label:
            return None
        known = [*getattr(self.predictor.predictor, "classes", []), *self.predictor.memory.labels]
        label = next((k for k in known if k.casefold() == label.casefold()), label)  # "Hello" is "hello"
        self.predictor.memory.add(record.frames, label, record.candidates[0][0] if record.candidates else None)
        self._undo.append((record, record.word))
        self._show(record, label)
        self.resume()
        return label

    def undo(self) -> str | None:
        """Take back the last correction made since the app started."""
        if not self._undo:
            return None
        record, before = self._undo.pop()
        label = self.predictor.memory.undo_last()
        self._show(record, before)
        return label

    def _show(self, record: SignRecord, word: str | None) -> None:
        """Change the record's word in the on-screen sentence (if it is still there)."""
        words = self.recognizer.words
        if record in self.records:
            later = [r for r in self.records if r.word is not None]
            after = len(later) - later.index(record) - 1 if record in later else sum(
                r.word is not None for r in list(self.records)[self.records.index(record) + 1 :])
            at = len(words) - after - (record.word is not None)
            if record.word is None:
                if word is not None and at >= 0:
                    words.insert(at, word)
            elif at >= 0 and words[at] == record.word:  # else: cleared or undone by the user
                words[at : at + 1] = [word] if word is not None else []
        record.word = word


def ask_word(title: str = "Letstalk") -> str | None:
    """A small window to type a word. OpenCV windows can't take Bangla keyboard input."""
    import tkinter as tk
    from tkinter import simpledialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        return simpledialog.askstring(title, "What was this sign?", parent=root)
    finally:
        root.destroy()
