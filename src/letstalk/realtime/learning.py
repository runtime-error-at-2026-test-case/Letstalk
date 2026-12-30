"""Learning mode: the app shows a word, the learner signs it, the app scores the attempt.

    python app.py --lang en --user me --learn

An attempt is scored against the word that was asked for, which is easier than recognising
any sign, so the live confidence threshold isn't used. Two things are looked at:

* **rank**: how high the word is among the model's guesses,
* **similarity**: how close the clip's fingerprint is to the direction the model learned for
  that word (cosine, 1 = identical). It comes from the model file alone, so no dataset is needed.

Only scores are kept, in ``user_data/<user>/progress.csv``. Attempts are **never** saved as clips
or used for training, and the user's own corrections are ignored here: otherwise a learner's
mistake could teach the app that the mistake is right.
"""

from __future__ import annotations

import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from letstalk.realtime.recognizer import RecognizerConfig, SignRecognizer

# Measured 25 Dec on held-out ISLR signers, see docs/RESULTS.md ("Learning mode").
RIGHT_SIMILARITY = 0.4
CLOSE_SIMILARITY = 0.2
RIGHT, CLOSE, MISS = "right", "close", "miss"
POINTS = {RIGHT: 1.0, CLOSE: 0.5, MISS: 0.0}
COUNTS = (RIGHT, CLOSE, MISS)


def is_right(rank, similarity):
    """``rank`` 0 = the model's first guess. Works on numbers and on arrays."""
    return ((rank == 0) & (similarity >= CLOSE_SIMILARITY)) | (similarity >= RIGHT_SIMILARITY)


def is_close(rank, similarity):
    return ((rank < 5) | (similarity >= CLOSE_SIMILARITY)) & ~np.asarray(is_right(rank, similarity))


def verdict(rank: int, similarity: float) -> str:
    return RIGHT if is_right(rank, similarity) else CLOSE if is_close(rank, similarity) else MISS


def practice_words(classes: list[str], per_sign_csv: Path, min_top1: float = 0.5) -> list[str]:
    """The words to practise: those the model gets right at least half the time, if ``letstalk.evaluate``
    has measured it. A learner shouldn't be told "try again" because the model is bad at a sign."""
    if not per_sign_csv.exists():
        return list(classes)
    with open(per_sign_csv, encoding="utf-8-sig", newline="") as f:
        top1 = {row["sign"]: float(row["top1"] or "nan") for row in csv.DictReader(f)}
    return [w for w in classes if not top1.get(w, 1.0) < min_top1] or list(classes)


class Progress:
    """Scores per word. ``score`` runs from 0 to 1 and favours recent attempts."""

    FIELDS = ("lang", "word", *COUNTS, "score", "last")
    RECENT = 0.4  # weight of the newest attempt

    def __init__(self, path: Path, lang: str):
        self.path, self.lang = Path(path), lang
        self.rows: dict[tuple[str, str], dict] = {}
        self._warned = False
        if self.path.exists():
            with open(self.path, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    self.rows[r["lang"], r["word"]] = {
                        **r, **{k: int(r[k]) for k in COUNTS}, "score": float(r["score"])}

    def get(self, word: str) -> dict | None:
        return self.rows.get((self.lang, word))

    def attempts(self, word: str) -> int:
        row = self.get(word)
        return sum(row[k] for k in COUNTS) if row else 0

    def record(self, word: str, result: str) -> None:
        old = self.get(word)
        row = dict(old) if old else {"lang": self.lang, "word": word, **dict.fromkeys(COUNTS, 0)}
        row[result] += 1
        points = POINTS[result]
        row["score"] = round(old["score"] + self.RECENT * (points - old["score"]), 3) if old else points
        row["last"] = time.strftime("%Y-%m-%d %H:%M")
        self.restore(word, row)

    def restore(self, word: str, row: dict | None) -> None:
        """Set a word's row (``None`` removes it) and save."""
        if row is None:
            self.rows.pop((self.lang, word), None)
        else:
            self.rows[self.lang, word] = row
        self._save()

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8-sig", newline="") as f:  # the BOM lets Excel show Bangla
                writer = csv.DictWriter(f, self.FIELDS)
                writer.writeheader()
                writer.writerows(self.rows.values())
            tmp.replace(self.path)
        except OSError as e:  # usually: the file is open in Excel. The next attempt saves everything
            if not self._warned:
                print(f"progress not saved yet, is {self.path} open in another program? ({e})", flush=True)
            self._warned = True


@dataclass
class Attempt:
    word: str
    result: str  # right, close or miss
    similarity: float
    guess: str | None  # another word it clearly looked like


class Learner:
    TRIES = 3  # attempts per word before moving on; the word comes back later
    PAUSE = 1.5  # seconds to read the result
    MAX_WAIT = 4.0  # then go on even if the hands are still up
    WEAK = 0.6  # words scoring below this are asked more often

    def __init__(self, predictor, progress: Progress, words: list[str], cfg: RecognizerConfig | None = None,
                 rng: random.Random | None = None):
        if not words:
            raise ValueError("no words to practise")
        self.predictor, self.progress, self.words = predictor, progress, list(words)
        self.rng = rng or random.Random()
        self.recognizer = SignRecognizer(self._classify, cfg or RecognizerConfig())
        self.history: list[Attempt] = []  # this session
        self.message = "show the sign"
        self._recent: list[str] = []
        self._scored: Attempt | None = None
        self._paused_at: float | None = None
        self._undo: tuple[str, dict | None] | None = None
        self._next()

    # --- choosing words
    def _next(self) -> None:
        # Don't repeat the last 3 words, unless there are hardly any others.
        blocked = self._recent[-min(3, len(self.words) - 1):] if len(self.words) > 1 else []
        pool = [w for w in self.words if w not in blocked]
        weak = [w for w in pool if self.progress.attempts(w) and self.progress.get(w)["score"] < self.WEAK]
        if weak and self.rng.random() < 0.5:
            self.target = self.rng.choices(weak, [1.05 - self.progress.get(w)["score"] for w in weak])[0]
        else:
            fewest = min(map(self.progress.attempts, pool))
            self.target = self.rng.choice([w for w in pool if self.progress.attempts(w) == fewest])
        self._recent = (self._recent + [self.target])[-3:]
        self.tries, self.done = 0, False

    # --- scoring
    def _classify(self, frames: np.ndarray) -> list[tuple[str, float]]:
        rank, similarity, guesses = self.predictor.compare(frames, self.target)
        word, p = guesses[0]
        guess = word if word != self.target and p >= 0.3 else None
        self._scored = Attempt(self.target, verdict(rank, similarity), similarity, guess)
        return guesses

    def update(self, landmarks: np.ndarray, t: float) -> Attempt | None:
        """Feed one camera frame. Returns the attempt if one was just scored."""
        if self._paused_at is not None:
            waited = t - self._paused_at
            hands = self.recognizer._hand_points(landmarks) is not None
            if waited < self.PAUSE or (hands and waited < self.MAX_WAIT):
                return None  # otherwise lowering the hands would count as an attempt
            self._paused_at = None
            if self.done:
                self._next()
                self.message = "show the sign"
        was_signing = self.recognizer.is_signing
        if self.recognizer.update(landmarks, t) is None:
            if was_signing and not self.recognizer.is_signing:
                self.message = "too short to score, not counted. Sign it again, a bit slower"
            return None
        attempt = self._scored
        self._undo = (attempt.word, self.progress.get(attempt.word))
        self.progress.record(attempt.word, attempt.result)
        self.history.append(attempt)
        self.tries += 1
        self.done = attempt.result == RIGHT or self.tries >= self.TRIES
        self._paused_at = t
        if attempt.result == RIGHT:
            self.message = "Right!"
        else:
            self.message = "Close" if attempt.result == CLOSE else "Not yet"
            if attempt.guess:
                self.message += f", it looked like: {attempt.guess}"
            self.message += ". It will come back later" if self.done else f". Try again ({self.tries + 1} of {self.TRIES})"
        return attempt

    # --- keys
    def skip(self) -> None:
        self._next()
        self._paused_at = None
        self.recognizer.reset_segment()
        self.message = "skipped, not counted. Show this sign"

    def undo(self) -> str:
        """Forget the last attempt, e.g. when reaching for the keyboard was taken for a sign."""
        if self._undo is None:
            return "no attempt to undo"
        word, row = self._undo
        self._undo = None
        self.history.pop()
        self.progress.restore(word, row)
        if word == self.target:
            self.tries, self.done = self.tries - 1, False
        self.message = f"last attempt at '{word}' not counted"
        return self.message

    # --- what the user sees
    @property
    def title(self) -> str:
        return f"Sign: {self.target}"

    def summary(self) -> str:
        if not self.history:
            return "no attempts"
        words = list(dict.fromkeys(a.word for a in self.history))
        right = {a.word for a in self.history if a.result == RIGHT}
        text = f"practised {len(words)} words in {len(self.history)} attempts, {len(right)} right"
        missed = [w for w in words if w not in right]
        return text + (f". To practise more: {', '.join(missed)}" if missed else "")


def learning_key(key: int, learner: Learner) -> bool:
    """Handle a learning-mode key. True if it was one."""
    if key == ord(" "):
        learner.skip()
    elif key == ord("z"):
        learner.undo()
    else:
        return False
    return True
