"""Learning mode: scoring, choosing words, progress file, keys, and the app loop without a camera."""

import random

import numpy as np
import pytest

from letstalk import app as app_module
from letstalk import evaluate as ev
from letstalk import landmarks as lm
from letstalk.checkpoint import Predictor
from letstalk.realtime.learning import (CLOSE, MISS, RIGHT, Learner, Progress, learning_key, practice_words, verdict)
from tests.helpers import fake_sequence

WORDS = ["hello", "thanks", "yes", "no", "book"]


class FakeModel:
    """``compare`` gives whatever result the test asked for."""

    def __init__(self):
        self.next = (0, 0.8, "hello")

    def compare(self, frames, word):
        rank, similarity, guess = self.next
        return rank, similarity, [(guess or word, 0.9)]


class Session:
    def __init__(self, tmp_path, words=WORDS, seed=0):
        self.model, self.t = FakeModel(), 0.0
        self.progress = Progress(tmp_path / "me" / "progress.csv", "en")
        self.learner = Learner(self.model, self.progress, words, rng=random.Random(seed))

    def feed(self, frames):
        out = []
        for f in frames:
            self.t += 1 / 15
            out.append(self.learner.update(f, self.t))
        return [a for a in out if a]

    def sign(self, rank, similarity, guess=None):
        """One attempt, then hands down until the app listens again."""
        self.model.next = (rank, similarity, guess)
        attempts = self.feed(fake_sequence(20)) + self.feed([lm.empty_frame()] * 30)
        assert len(attempts) == 1
        return attempts[0]


def test_verdicts():
    assert verdict(0, 0.7) == RIGHT and verdict(0, 0.25) == RIGHT
    assert verdict(3, 0.45) == RIGHT  # not the first guess, but very similar
    assert verdict(0, 0.05) == CLOSE  # first guess, but like no sign the model knows
    assert verdict(4, 0.1) == CLOSE and verdict(20, 0.3) == CLOSE
    assert verdict(5, 0.1) == MISS


def test_right_moves_on_and_a_miss_allows_three_tries(tmp_path):
    s = Session(tmp_path)
    first = s.learner.target
    assert s.sign(0, 0.8).result == RIGHT
    second = s.learner.target
    assert second != first
    for _ in range(3):
        assert s.learner.target == second
        s.sign(50, 0.0, "wake")
    assert s.learner.target != second
    assert s.progress.get(second)["miss"] == 3 and s.progress.get(second)["score"] == 0
    assert "2 words in 4 attempts, 1 right" in s.learner.summary() and second in s.learner.summary()


def test_message_names_the_other_sign(tmp_path):
    s = Session(tmp_path)
    s.model.next = (2, 0.1, "wake")
    s.feed(np.concatenate([fake_sequence(20), [lm.empty_frame()] * 6]))
    assert "Close" in s.learner.message and "wake" in s.learner.message and "2 of 3" in s.learner.message


def test_hands_still_up_after_a_result_are_not_a_new_attempt(tmp_path):
    s = Session(tmp_path)
    s.model.next = (50, 0.0, None)
    assert len(s.feed(fake_sequence(20)) + s.feed([lm.empty_frame()] * 6)) == 1
    s.feed(fake_sequence(40, seed=1))  # 2.7 s of movement: less than MAX_WAIT
    assert not s.learner.recognizer.is_signing
    assert s.feed([lm.empty_frame()] * 10) == []


def test_a_too_short_sign_is_explained_and_not_counted(tmp_path):
    s = Session(tmp_path)
    assert s.feed(np.concatenate([fake_sequence(4), [lm.empty_frame()] * 6])) == []
    assert "too short" in s.learner.message and s.learner.history == [] and s.learner.tries == 0


def test_missed_words_come_back_more_often(tmp_path):
    s = Session(tmp_path, words=[f"w{i}" for i in range(20)])
    for w in s.learner.words:
        s.progress.record(w, MISS if w == "w3" else RIGHT)
    asked = []
    for _ in range(400):
        s.learner._next()
        asked.append(s.learner.target)
    assert asked.count("w3") > 60  # an even choice would be 20
    assert all(a != b for a, b in zip(asked, asked[1:]))


def test_one_or_two_words_still_work(tmp_path):
    for n in (1, 2):
        s = Session(tmp_path / str(n), words=WORDS[:n])
        for _ in range(4):
            s.sign(0, 0.9)
    with pytest.raises(ValueError):
        Session(tmp_path, words=[])


def test_progress_file_keeps_both_languages(tmp_path):
    path = tmp_path / "u" / "progress.csv"
    Progress(path, "en").record("hello", RIGHT)
    bn = Progress(path, "bn")
    bn.record("চা", MISS)
    bn.record("চা", RIGHT)
    en = Progress(path, "en")
    assert en.get("hello")["right"] == 1 and en.get("চা") is None
    row = Progress(path, "bn").get("চা")
    assert (row["miss"], row["right"], row["score"]) == (1, 1, 0.4)


def test_a_locked_progress_file_does_not_stop_the_session(tmp_path, monkeypatch, capsys):
    p = Progress(tmp_path / "progress.csv", "en")
    with monkeypatch.context() as m:
        m.setattr("pathlib.Path.replace", lambda *a: (_ for _ in ()).throw(PermissionError("in use")))
        p.record("hello", RIGHT), p.record("hello", RIGHT)
    assert capsys.readouterr().out.count("not saved") == 1
    p.record("yes", RIGHT)
    assert Progress(tmp_path / "progress.csv", "en").get("hello")["right"] == 2


def test_keys(tmp_path):
    s = Session(tmp_path)
    word = s.learner.target
    s.sign(50, 0.0)
    assert learning_key(ord("z"), s.learner)
    assert s.progress.get(word) is None and s.learner.history == [] and s.learner.tries == 0
    learning_key(ord("z"), s.learner)  # nothing left: no crash
    assert learning_key(ord(" "), s.learner)
    assert s.learner.target != word and s.progress.attempts(word) == 0
    assert not learning_key(ord("1"), s.learner) and not learning_key(ord("n"), s.learner)


def test_practice_words_leaves_out_signs_the_model_is_bad_at(tmp_path):
    csv = tmp_path / "per_sign.csv"
    assert practice_words(WORDS, csv) == WORDS
    csv.write_text("sign,clips,top1\nhello,10,0.9\nthanks,10,0.04\nyes,0,\n", encoding="utf-8")
    assert practice_words(WORDS, csv) == ["hello", "yes", "no", "book"]
    csv.write_text("sign,clips,top1\nhello,10,0.1\n", encoding="utf-8")
    assert practice_words(["hello"], csv) == ["hello"]


@pytest.mark.parametrize("sign", ["hello", "thanks", "yes"])
def test_compare_agrees_with_predict(tiny_checkpoint, sign):
    p = Predictor(tiny_checkpoint)
    clip = fake_sequence(24, seed=1)
    rank, similarity, guesses = p.compare(clip, sign)
    expected = p.predict(clip, top_k=3)
    assert [w for w, _ in guesses] == [w for w, _ in expected]
    assert guesses[rank][0] == sign and -1 <= similarity <= 1
    weight = p.model.head[-1].weight[p.labels[sign]].detach().numpy()
    assert similarity == pytest.approx(float(p.embed(clip) @ weight / np.linalg.norm(weight)), abs=1e-4)


def test_practice_stats_by_hand():
    weights = np.eye(8, dtype=np.float32) * 3
    embs = np.eye(8, dtype=np.float32)[[0, 1]]
    top5 = np.array([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])
    s = ev.practice_stats(top5, np.array([0, 5]), embs, weights)
    assert s["correct_sign_right"] == 0.5 and s["correct_sign_close"] == 0.0
    # clip 2 looks like sign 1 (right); signs 1-4 (clip 1) and 0, 2, 3, 4 (clip 2) are in the first five
    assert s["other_sign_right"] == pytest.approx(1 / 14) and s["other_sign_close"] == pytest.approx(8 / 14)


# --- the app loop, with a fake camera
class FakeCamera:
    shape, backend = (480, 640, 3), "FAKE"
    n = 70

    def __init__(self, *a, **k):
        self.i = 0

    def read(self):
        self.i += 1
        return (np.zeros(self.shape, np.uint8), self.i / 15) if self.i <= self.n else (None, 0.0)

    def release(self):
        pass


class FakeExtractor:
    def __enter__(self):
        self.frames = list(np.concatenate([fake_sequence(20), [lm.empty_frame()] * 50]))
        return self

    def __exit__(self, *exc):
        pass

    def __call__(self, frame, ms):
        return self.frames.pop(0)

    def draw(self, frame):
        pass


@pytest.fixture
def no_camera(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_module, "ThreadedCamera", FakeCamera)
    monkeypatch.setattr(app_module, "HolisticExtractor", FakeExtractor)
    monkeypatch.setattr(app_module.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(app_module.cv2, "waitKey", lambda *a: 255)
    monkeypatch.setattr(app_module.cv2, "destroyAllWindows", lambda: None)
    return tmp_path


def test_app_learning_session_saves_scores_only(no_camera, tiny_checkpoint, capsys):
    app_module.main(["--model", str(tiny_checkpoint), "--user", "me", "--learn"])
    assert "practised 1 words in 1 attempts" in capsys.readouterr().out
    # Never clips or corrections: attempts must not become training data.
    assert [p.name for p in (no_camera / "user_data").rglob("*") if p.is_file()] == ["progress.csv"]


def test_app_runs_on_without_a_virtual_camera(no_camera, tiny_checkpoint, monkeypatch, capsys):
    pyvirtualcam = pytest.importorskip("pyvirtualcam")

    def missing(**kwargs):
        raise RuntimeError("OBS Virtual Camera device not found")

    monkeypatch.setattr(pyvirtualcam, "Camera", missing)
    app_module.main(["--model", str(tiny_checkpoint), "--virtual-cam"])
    out = capsys.readouterr().out
    assert "Install OBS Studio" in out and "camera stopped" in out


def test_learn_needs_a_user():
    with pytest.raises(SystemExit):
        app_module.parse_args(["--model", "m.pt", "--learn"])
