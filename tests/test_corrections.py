"""Correcting signs in the app: keys, sentence, memory and undo."""

import numpy as np
import pytest

from letstalk.app import correction_key, default_checkpoint, language, parse_args
from letstalk.memory import AdaptivePredictor, CorrectionMemory
from letstalk.realtime.corrections import Corrector
from letstalk.realtime.recognizer import Event, SignRecognizer


class FakeModel:
    """A clip is filled with one number k; its fingerprint is the k-th axis, so only equal clips match."""

    classes = ["hello", "thanks", "yes"]

    def predict(self, frames, top_k=5):
        return [("hello", 0.9), ("thanks", 0.06), ("yes", 0.04)]

    def embed(self, frames):
        return np.eye(8, dtype=np.float32)[int(frames.flat[0])]


@pytest.fixture
def app(tmp_path):
    adaptive = AdaptivePredictor(FakeModel(), CorrectionMemory(tmp_path / "me", FakeModel().embed))
    rec = SignRecognizer(adaptive.predict)
    return Corrector(adaptive, rec)


def sign(c, k, sure=True):
    """Pretend the recognizer classified clip k."""
    cands = c.predictor.predict(np.full((4, 543, 3), k, np.float32))
    word = cands[0][0] if sure else None
    if word:
        c.recognizer.words.append(word)
    c.add(Event(word, cands[0][1], cands, 4, 0.5))
    return cands[0][0]


def press(c, key, typed=None):
    return correction_key(ord(key), c, lambda: typed)


def test_number_key_corrects_and_the_sign_is_recognised_next_time(app):
    sign(app, 1)
    assert "2 thanks" in app.describe()
    assert "learned: thanks" in press(app, "2")
    assert app.recognizer.words == ["thanks"]
    assert sign(app, 1) == "thanks"  # same sign again: the correction wins
    assert sign(app, 2) == "hello"  # another sign is unaffected
    assert app.predictor.memory.df["predicted"].tolist() == ["hello"]


def test_new_word_and_unsure_sign(app):
    sign(app, 1, sure=False)
    press(app, "n", "আমার  নাম ")
    assert app.recognizer.words == ["আমার নাম"]
    assert sign(app, 1) == "আমার নাম"
    press(app, "n", "Thanks")  # typed with a capital: the model's own word is used
    assert app.predictor.memory.labels[-1] == "thanks"


def test_cancelled_dialog_and_bad_number_change_nothing(app):
    assert press(app, "1") is None  # nothing signed yet
    sign(app, 1)
    assert press(app, "n", None) is None and press(app, "5") is None
    assert len(app.predictor.memory) == 0 and app.recognizer.words == ["hello"]


def test_going_back_corrects_the_earlier_clip(app):
    sign(app, 1)
    sign(app, 2, sure=False)  # reaching for the keyboard looked like a sign
    sign(app, 3)
    press(app, "b"), press(app, "b"), press(app, "b")
    assert app.paused and "PAUSED" in app.describe()
    press(app, "3")
    assert not app.paused
    assert app.recognizer.words == ["yes", "hello"]
    assert sign(app, 1) == "yes" and sign(app, 3) == "hello"


def test_unsure_sign_is_inserted_in_order(app):
    sign(app, 1), sign(app, 2, sure=False), sign(app, 3)
    press(app, "b"), press(app, "b"), press(app, "2")
    assert app.recognizer.words == ["hello", "thanks", "hello"]


def test_undo_restores_sentence_and_memory(app):
    sign(app, 1)
    sign(app, 2, sure=False)
    press(app, "2")
    assert app.recognizer.words == ["hello", "thanks"]
    assert "removed" in press(app, "z")
    assert app.recognizer.words == ["hello"] and len(app.predictor.memory) == 0
    assert press(app, "z") == "no correction to undo"  # earlier sessions are never touched


def test_correcting_after_clearing_the_sentence(app):
    sign(app, 1)
    app.recognizer.clear()
    press(app, "2")
    assert app.recognizer.words == [] and len(app.predictor.memory) == 1


def test_space_cancels_the_pause(app):
    sign(app, 1)
    press(app, "b")
    assert press(app, " ") == "ready" and not app.paused


def test_language_and_user_options(tmp_path, monkeypatch):
    assert language(["hello"]) == "en" and language(["TV", "চা"]) == "bn"
    with pytest.raises(SystemExit, match="bdslw60"):
        default_checkpoint("bn", tmp_path)
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/islr_cnn_transformer.pt").touch()
    monkeypatch.chdir(tmp_path)
    assert parse_args(["--lang", "en"]).model.endswith("islr_cnn_transformer.pt")
    for bad in (["--user", "me"], ["--lang", "en", "--user", "../x"], ["--lang", "en", "--model", "m.pt"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_bangla_uses_the_model_with_more_words(tmp_path):
    (tmp_path / "bdslw60_cnn_transformer.pt").touch()
    assert default_checkpoint("bn", tmp_path).endswith("bdslw60_cnn_transformer.pt")
    (tmp_path / "bdslw401_cnn_transformer.pt").touch()
    assert default_checkpoint("bn", tmp_path).endswith("bdslw401_cnn_transformer.pt")
