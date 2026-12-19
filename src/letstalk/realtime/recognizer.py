"""Turn a live stream of landmark frames into recognised words.

Models are trained on clips containing exactly one sign, so live video has to
be cut into sign-sized segments. A segment:

* starts when a hand appears,
* ends when the hands drop out of view, or stay still for a moment
  (the natural pause between signs), or the segment gets too long.

The segment is then classified once; a word is emitted only if the model is
confident enough. This avoids the flickering you get from classifying every
frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from letstalk import landmarks as lm

Classifier = Callable[[np.ndarray], list[tuple[str, float]]]


@dataclass
class RecognizerConfig:
    min_frames: int = 12          # ignore blips shorter than this (~0.4 s at 30 fps)
    max_frames: int = 90          # force a decision after ~3 s
    rest_frames: int = 6          # hands gone this long -> sign ended
    still_frames: int = 10        # hands still this long -> sign ended
    still_threshold: float = 0.006  # mean hand-point movement per frame (image-normalised units)
    lead_in: int = 4              # frames kept before movement starts
    threshold: float = 0.55       # minimum confidence to emit a word
    max_words: int = 12           # words kept in the on-screen sentence


@dataclass
class Event:
    word: str | None
    confidence: float
    candidates: list[tuple[str, float]]
    n_frames: int


@dataclass
class SignRecognizer:
    classify: Classifier
    cfg: RecognizerConfig = field(default_factory=RecognizerConfig)

    def __post_init__(self):
        self.words: list[str] = []
        self.last_event: Event | None = None
        self._segment: list[np.ndarray] = []
        self._absent = 0
        self._still = 0
        self._prev_hand: np.ndarray | None = None

    @property
    def is_signing(self) -> bool:
        return bool(self._segment)

    @property
    def sentence(self) -> str:
        return " ".join(self.words)

    def clear(self) -> None:
        self.words.clear()

    def undo(self) -> None:
        if self.words:
            self.words.pop()

    def reset_segment(self) -> None:
        self._segment, self._absent, self._still, self._prev_hand = [], 0, 0, None

    @staticmethod
    def _hand_points(frame: np.ndarray) -> np.ndarray | None:
        hands = frame[np.concatenate([lm.LEFT_HAND, lm.RIGHT_HAND]), :2]
        if np.isnan(hands).all():
            return None
        return hands

    @staticmethod
    def _movement(a: np.ndarray, b: np.ndarray) -> float:
        """Mean displacement of hand points visible in both frames.

        Per-point (not the hands' centre), so two hands moving in opposite
        directions, which is common in signing, still counts as movement.
        """
        d = np.linalg.norm(a - b, axis=-1)
        d = d[np.isfinite(d)]
        # A hand appearing or disappearing is movement too.
        return float(d.mean()) if d.size else float("inf")

    def update(self, frame: np.ndarray) -> Event | None:
        """Feed one ``(543, 3)`` frame. Returns an Event when a segment is classified."""
        hands = self._hand_points(frame)

        if hands is None:
            if not self._segment:
                return None
            self._absent += 1
            self._segment.append(frame)
            if self._absent >= self.cfg.rest_frames:
                # Drop the trailing hand-less frames before classifying.
                return self._finish(self._segment[: -self._absent])
            return None

        self._absent = 0
        if self._prev_hand is not None:
            moved = self._movement(hands, self._prev_hand)
            self._still = self._still + 1 if moved < self.cfg.still_threshold else 0
        self._prev_hand = hands
        self._segment.append(frame)

        n = len(self._segment)
        if n >= self.cfg.max_frames:
            return self._finish(self._segment)
        if self._still >= self.cfg.still_frames:
            moving = n - self._still
            if moving >= self.cfg.min_frames:
                # Signing happened, then a pause: classify the moving part.
                return self._finish(self._segment[:moving])
            # Hands held still with no real sign yet: keep only a short lead-in
            # so a resting hand never turns into a fake sign.
            self._segment = self._segment[-self.cfg.lead_in:]
        return None

    def _finish(self, frames: list[np.ndarray]) -> Event | None:
        self.reset_segment()
        if len(frames) < self.cfg.min_frames:
            return None
        candidates = self.classify(np.stack(frames))
        word, conf = candidates[0] if candidates else (None, 0.0)
        accepted = word if conf >= self.cfg.threshold else None
        if accepted:
            self.words.append(accepted)
            del self.words[: -self.cfg.max_words]
        self.last_event = Event(accepted, conf, candidates, len(frames))
        return self.last_event
