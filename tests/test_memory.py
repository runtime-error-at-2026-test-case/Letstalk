import numpy as np
import pytest

from letstalk.checkpoint import Predictor
from letstalk.memory import AdaptivePredictor, CorrectionMemory
from tests.helpers import fake_sequence


@pytest.fixture
def predictor(tiny_checkpoint):
    return Predictor(tiny_checkpoint)


def test_embedding_is_unit_length_and_deterministic(predictor):
    clip = fake_sequence(25, seed=7)
    a, b = predictor.embed(clip), predictor.embed(clip)
    assert a.ndim == 1
    assert abs(np.linalg.norm(a) - 1) < 1e-5
    np.testing.assert_allclose(a, b)


def test_correction_teaches_a_new_sign(predictor, tmp_path):
    mem = CorrectionMemory(tmp_path / "me", predictor.embed)
    ap = AdaptivePredictor(predictor, mem)
    clip = fake_sequence(25, seed=7)

    before = ap.predict(clip)
    assert before[0][0] in predictor.classes and ap.last_source == "model"

    ap.correct("আমার নাম")  # a sign the model has never seen, in Bangla
    after = ap.predict(clip)
    assert after[0][0] == "আমার নাম"
    assert after[0][1] > 0.99
    assert ap.last_source == "memory"
    assert len(after) <= 5 and len({w for w, _ in after}) == len(after)  # no duplicates


def test_corrections_persist_and_can_be_undone(predictor, tmp_path):
    clip = fake_sequence(25, seed=7)
    mem = CorrectionMemory(tmp_path / "me", predictor.embed)
    mem.add(clip, "hello", predicted="yes")
    mem.add(clip, "thanks")

    reloaded = CorrectionMemory(tmp_path / "me", predictor.embed)
    assert len(reloaded) == 2 and reloaded.labels == ["hello", "thanks"]
    assert reloaded.undo_last() == "thanks"
    assert len(CorrectionMemory(tmp_path / "me", predictor.embed)) == 1


def test_conflicting_corrections_do_not_override(predictor, tmp_path):
    """Same clip taught as two different words: too ambiguous, so trust the model."""
    clip = fake_sequence(25, seed=7)
    mem = CorrectionMemory(tmp_path / "me", predictor.embed)
    mem.add(clip, "alpha")
    mem.add(clip, "beta")
    ap = AdaptivePredictor(predictor, mem)
    ap.predict(clip)
    assert ap.last_source == "model"


def test_threshold_blocks_weak_matches(predictor, tmp_path):
    mem = CorrectionMemory(tmp_path / "me", predictor.embed)
    mem.add(fake_sequence(25, seed=7), "custom")
    ap = AdaptivePredictor(predictor, mem, threshold=1.01)  # impossible to reach
    ap.predict(fake_sequence(25, seed=7))
    assert ap.last_source == "model"


def test_correct_before_any_prediction_fails(predictor, tmp_path):
    ap = AdaptivePredictor(predictor, CorrectionMemory(tmp_path / "me", predictor.embed))
    with pytest.raises(RuntimeError):
        ap.correct("hello")


def test_empty_label_rejected(predictor, tmp_path):
    mem = CorrectionMemory(tmp_path / "me", predictor.embed)
    with pytest.raises(ValueError):
        mem.add(fake_sequence(10), "  ")
