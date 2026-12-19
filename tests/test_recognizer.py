import numpy as np

from letstalk.realtime.recognizer import RecognizerConfig, SignRecognizer
from tests.helpers import fake_sequence


class FakeClassifier:
    def __init__(self, word="hello", conf=0.9):
        self.word, self.conf, self.calls = word, conf, []

    def __call__(self, frames):
        self.calls.append(len(frames))
        return [(self.word, self.conf), ("other", 1 - self.conf)]


def feed(rec, frames):
    return [e for f in frames if (e := rec.update(f)) is not None]


def test_sign_then_hands_down_emits_word():
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig(min_frames=10, rest_frames=5))
    events = feed(rec, np.concatenate([fake_sequence(30), fake_sequence(10, hands=False)]))
    assert len(events) == 1
    assert events[0].word == "hello"
    assert clf.calls == [30]  # trailing hand-less frames are dropped
    assert rec.sentence == "hello"


def test_low_confidence_is_not_emitted():
    rec = SignRecognizer(FakeClassifier(conf=0.3), RecognizerConfig(min_frames=10, threshold=0.5))
    events = feed(rec, np.concatenate([fake_sequence(30), fake_sequence(10, hands=False)]))
    assert len(events) == 1 and events[0].word is None
    assert rec.sentence == ""


def test_short_blip_is_ignored():
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig(min_frames=12))
    feed(rec, np.concatenate([fake_sequence(5), fake_sequence(10, hands=False)]))
    assert clf.calls == []


def test_still_hands_never_become_a_sign():
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig(min_frames=10, max_frames=60))
    feed(rec, fake_sequence(300, motion=0.0))
    assert clf.calls == []


def test_pause_between_signs_splits_them():
    clf = FakeClassifier()
    cfg = RecognizerConfig(min_frames=10, still_frames=8)
    rec = SignRecognizer(clf, cfg)
    sign = fake_sequence(25)
    pause = np.repeat(sign[-1:], 12, axis=0)
    feed(rec, np.concatenate([sign, pause, sign, pause]))
    assert len(clf.calls) == 2
    assert rec.sentence == "hello hello"


def test_long_signing_is_cut_at_max_frames():
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig(max_frames=40))
    feed(rec, fake_sequence(100))
    assert clf.calls and max(clf.calls) == 40


def test_clear_and_undo():
    rec = SignRecognizer(FakeClassifier(), RecognizerConfig(min_frames=5))
    rec.words = ["a", "b"]
    rec.undo()
    assert rec.words == ["a"]
    rec.clear()
    assert rec.sentence == ""
