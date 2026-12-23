"""Turn a live stream of landmark frames into recognised words.

Models are trained on clips containing exactly one sign, so live video has to
be cut into sign-sized segments. A segment:

* starts when a hand appears,
* ends when the hands drop out of view, or stay still for a moment
  (the natural pause between signs), or the segment gets too long.

The segment is then classified once, and a word is emitted only if the model is
confident enough. This avoids the flickering you get from classifying every
frame.

All timings are in **seconds** and motion is measured **per second**, so the
behaviour is the same whether the camera loop runs at 30 fps or at the
~11 fps a laptop CPU manages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from letstalk import landmarks as lm

Classifier = Callable[[np.ndarray], list[tuple[str, float]]]
_DEFAULT_FPS = 30.0  # clock used when update() gets no timestamp (tests, files)


@dataclass
class RecognizerConfig:
    min_duration: float = 0.4    # ignore blips shorter than this
    max_duration: float = 3.0    # force a decision after this long
    rest_duration: float = 0.2   # hands gone this long -> sign ended
    still_duration: float = 0.33  # hands still this long -> sign ended
    still_speed: float = 0.18    # hand-point speed below this counts as still (image widths/second)
    lead_in: float = 0.15        # kept from before movement starts
    threshold: float = 0.55      # minimum confidence to emit a word
    max_words: int = 12          # words kept in the on-screen sentence


@dataclass
class Event:
    word: str | None
    confidence: float
    candidates: list[tuple[str, float]]
    n_frames: int
    duration: float


@dataclass
class SignRecognizer:
    classify: Classifier
    cfg: RecognizerConfig = field(default_factory=RecognizerConfig)

    def __post_init__(self):
        self.words: list[str] = []
        self.last_event: Event | None = None
        self._clock = 0.0
        self.reset_segment()

    @property
    def is_signing(self) -> bool:
        return bool(self._frames)

    @property
    def sentence(self) -> str:
        return " ".join(self.words)

    def clear(self) -> None:
        self.words.clear()

    def undo(self) -> None:
        if self.words:
            self.words.pop()

    def reset_segment(self) -> None:
        self._frames: list[np.ndarray] = []
        self._times: list[float] = []
        self._absent_since: float | None = None
        self._still_since: float | None = None
        self._prev_hand: np.ndarray | None = None
        self._prev_t: float | None = None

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

    def update(self, frame: np.ndarray, t: float | None = None) -> Event | None:
        """Feed one ``(543, 3)`` frame captured at time ``t`` (seconds).

        Returns an Event when a segment has been classified.
        """
        if t is None:
            t = self._clock + 1.0 / _DEFAULT_FPS
        self._clock = t
        hands = self._hand_points(frame)

        if hands is None:
            if not self._frames:
                return None
            if self._absent_since is None:
                self._absent_since = t
            self._frames.append(frame)
            self._times.append(t)
            if t - self._absent_since >= self.cfg.rest_duration:
                # Classify only up to the last frame that had hands.
                keep = sum(1 for ts in self._times if ts < self._absent_since)
                return self._finish(keep)
            return None

        if self._absent_since is not None:
            # The hands were lost for a moment (common mid-sign) and are back. Speed across the gap is
            # unknown: distance / gap time would make moving hands look still. Leave the gap out of the
            # stillness clock instead.
            if self._still_since is not None:
                self._still_since += t - self._prev_t
            self._prev_hand = None
            self._absent_since = None
        if self._prev_hand is not None and t > self._prev_t:
            speed = self._movement(hands, self._prev_hand) / (t - self._prev_t)
            if speed < self.cfg.still_speed:
                if self._still_since is None:
                    self._still_since = self._prev_t
            else:
                self._still_since = None
        self._prev_hand, self._prev_t = hands, t
        self._frames.append(frame)
        self._times.append(t)

        if t - self._times[0] >= self.cfg.max_duration:
            return self._finish(len(self._frames))
        if self._still_since is not None and t - self._still_since >= self.cfg.still_duration:
            moving = sum(1 for ts in self._times if ts <= self._still_since)
            if moving >= 2 and self._times[moving - 1] - self._times[0] >= self.cfg.min_duration:
                # Signing happened, then a pause: classify the moving part.
                return self._finish(moving)
            # Hands held still with no real sign yet: keep only a short lead-in
            # so a resting hand never turns into a fake sign.
            start = next(i for i, ts in enumerate(self._times) if ts >= t - self.cfg.lead_in)
            self._frames, self._times = self._frames[start:], self._times[start:]
        return None

    def _finish(self, n: int) -> Event | None:
        frames, times = self._frames[:n], self._times[:n]
        self.reset_segment()
        if len(frames) < 2 or times[-1] - times[0] < self.cfg.min_duration:
            return None
        candidates = self.classify(np.stack(frames))
        word, conf = candidates[0] if candidates else (None, 0.0)
        accepted = word if conf >= self.cfg.threshold else None
        if accepted:
            self.words.append(accepted)
            del self.words[: -self.cfg.max_words]
        self.last_event = Event(accepted, conf, candidates, len(frames), times[-1] - times[0])
        return self.last_event
