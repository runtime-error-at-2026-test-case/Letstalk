"""Personal correction memory: the model learns from the user's corrections.

When the model gets a sign wrong, the user says what it really meant. The clip
is saved with that label in the user's own folder::

    user_data/<user>/<en|bn>/
        corrections.csv     path,label,predicted,created
        clips/*.npy         raw (T, 543, 3) landmarks

On the next prediction, the clip's fingerprint (``Predictor.embed``) is
compared with the stored ones. If it closely matches a corrected example, the
user's label wins. This works after 1-3 corrections, needs no retraining,
and lets users add brand-new signs. The saved clips are also the training data
for the later fine-tuning step.

Corrections stay in the user's folder. They only change the shared model after
someone reviews them, so a learner's mistakes don't spread to everyone.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

Embedder = Callable[[np.ndarray], np.ndarray]
_COLUMNS = ["path", "label", "predicted", "created"]


@dataclass
class MemoryMatch:
    label: str
    similarity: float  # cosine similarity in [-1, 1]
    runner_up: float  # best similarity of any *other* label (or -1)


class CorrectionMemory:
    def __init__(self, root: str | Path, embed: Embedder):
        self.root = Path(root)
        self.embed = embed
        (self.root / "clips").mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "corrections.csv"
        if self.index_path.exists():
            self.df = pd.read_csv(self.index_path, dtype=str, keep_default_na=False)
        else:
            self.df = pd.DataFrame(columns=_COLUMNS)
        # Fingerprints depend on the model, so they're recomputed on load
        # instead of being stored. That keeps them valid after retraining.
        self._labels: list[str] = list(self.df["label"])
        vecs = [self.embed(np.load(self.root / p)) for p in self.df["path"]]
        self._vecs = np.stack(vecs) if vecs else np.zeros((0, 0), np.float32)

    def __len__(self) -> int:
        return len(self._labels)

    @property
    def labels(self) -> list[str]:
        """Distinct labels the user has taught, in first-taught order."""
        return list(dict.fromkeys(self._labels))

    def add(self, frames: np.ndarray, label: str, predicted: str | None = None) -> None:
        """Store a clip with the label the user says is correct."""
        label = label.strip()
        if not label:
            raise ValueError("label must not be empty")
        rel = Path("clips") / f"{int(time.time() * 1000)}_{len(self.df)}.npy"
        np.save(self.root / rel, np.asarray(frames, np.float32))
        row = {"path": rel.as_posix(), "label": label, "predicted": predicted or "",
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.df.to_csv(self.index_path, index=False, encoding="utf-8")

        vec = self.embed(frames)[None]
        self._vecs = vec if len(self._labels) == 0 else np.concatenate([self._vecs, vec])
        self._labels.append(label)

    def undo_last(self) -> str | None:
        """Remove the most recent correction (e.g. a mis-click). Returns its label."""
        if not self._labels:
            return None
        last = self.df.iloc[-1]
        (self.root / last["path"]).unlink(missing_ok=True)
        self.df = self.df.iloc[:-1]
        self.df.to_csv(self.index_path, index=False, encoding="utf-8")
        self._vecs = self._vecs[:-1]
        return self._labels.pop()

    def match(self, vec: np.ndarray) -> MemoryMatch | None:
        """Closest taught label for a fingerprint (nearest example per label)."""
        if not self._labels:
            return None
        sims = self._vecs @ vec
        best: dict[str, float] = {}
        for label, s in zip(self._labels, sims):
            best[label] = max(best.get(label, -1.0), float(s))
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        runner = ranked[1][1] if len(ranked) > 1 else -1.0
        return MemoryMatch(ranked[0][0], ranked[0][1], runner)


class AdaptivePredictor:
    """Model predictions, overridden by the user's corrections when they match.

    ``predict`` returns ``[(word, confidence), ...]`` like ``Predictor.predict``,
    so it plugs straight into ``SignRecognizer``. When a memory match wins, its
    confidence is the cosine similarity rather than a probability.
    """

    # Measured 23 Dec by simulating users with held-out ISLR signers (docs/RESULTS.md). A fixed threshold of 0.6 let
    # many stored corrections override signs the model had right; comparing with the model's own confidence doesn't.
    DEFAULT_THRESHOLD = 0.5
    DEFAULT_LEAD = 0.1
    SURE_MATCH = 0.9  # this close always wins, so a confidently wrong sign can be corrected too

    def __init__(self, predictor, memory: CorrectionMemory, threshold: float = DEFAULT_THRESHOLD, margin: float = 0.03,
                 lead: float = DEFAULT_LEAD):
        self.predictor = predictor
        self.memory = memory
        self.threshold = threshold  # how close a clip must be to a corrected example
        self.margin = margin  # how much it must beat other taught labels
        self.lead = lead  # how much the similarity must beat the model's confidence
        self.last_frames: np.ndarray | None = None
        self.last_candidates: list[tuple[str, float]] = []
        self.last_source = "model"

    def wins(self, similarity: float, confidence: float) -> bool:
        """Is a correction this similar worth more than the model's guess with this confidence?"""
        return similarity >= max(self.threshold, min(confidence + self.lead, self.SURE_MATCH))

    def predict(self, frames: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        self.last_frames = frames
        candidates = self.predictor.predict(frames, top_k=top_k)
        self.last_source = "model"
        m = self.memory.match(self.predictor.embed(frames)) if len(self.memory) else None
        confidence = candidates[0][1] if candidates else 0.0
        if m and m.similarity - m.runner_up >= self.margin and self.wins(m.similarity, confidence):
            candidates = [(m.label, m.similarity)] + [(w, p) for w, p in candidates if w != m.label]
            candidates = candidates[:top_k]
            self.last_source = "memory"
        self.last_candidates = candidates
        return candidates

    def correct(self, label: str) -> None:
        """The last prediction was wrong: it should have been ``label``."""
        if self.last_frames is None:
            raise RuntimeError("nothing to correct yet")
        predicted = self.last_candidates[0][0] if self.last_candidates else None
        self.memory.add(self.last_frames, label, predicted)
