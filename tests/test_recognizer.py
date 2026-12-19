import numpy as np
import pytest

from letstalk.realtime.recognizer import RecognizerConfig, SignRecognizer
from tests.helpers import fake_sequence

FPS = 30.0  # SignRecognizer's clock when no timestamps are given


class FakeClassifier:
    def __init__(self, word="hello", conf=0.9):
        self.word, self.conf, self.calls = word, conf, []

    def __call__(self, frames):
        self.calls.append(len(frames))
        return [(self.word, self.conf), ("other", 1 - self.conf)]


def feed(rec, frames, fps=None):
    events = []
    for i, f in enumerate(frames):
        e = rec.update(f, None if fps is None else i / fps)
        if e is not None:
            events.append(e)
    return events


def secs(n_frames, fps=FPS):
    return n_frames / fps


def test_sign_then_hands_down_emits_word():
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig(min_duration=secs(10), rest_duration=secs(5)))
    events = feed(rec, np.concatenate([fake_sequence(30), fake_sequence(10, hands=False)]))
    assert len(events) == 1
    assert events[0].word == "hello"
    assert clf.calls == [30]  # trailing hand-less frames are dropped
    assert rec.sentence == "hello"


def test_low_confidence_is_not_emitted():
    rec = SignRecognizer(FakeClassifier(conf=0.3), RecognizerConfig(min_duration=secs(10), threshold=0.5))
    events = feed(rec, np.concatenate([fake_sequence(30), fake_sequence(10, hands=False)]))
    assert len(events) == 1 and events[0].word is None
    assert rec.sentence == ""


def test_short_blip_is_ignored():
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig(min_duration=secs(12)))
    feed(rec, np.concatenate([fake_sequence(5), fake_sequence(10, hands=False)]))
    assert clf.calls == []


def test_still_hands_never_become_a_sign():
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig(min_duration=secs(10), max_duration=secs(60)))
    feed(rec, fake_sequence(300, motion=0.0))
    assert clf.calls == []


def test_pause_between_signs_splits_them():
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig(min_duration=secs(10), still_duration=secs(8)))
    sign = fake_sequence(25)
    pause = np.repeat(sign[-1:], 12, axis=0)
    feed(rec, np.concatenate([sign, pause, sign, pause]))
    assert len(clf.calls) == 2
    assert rec.sentence == "hello hello"


def test_long_signing_is_cut_at_max_duration():
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig(max_duration=secs(40)))
    events = feed(rec, fake_sequence(100))
    assert events
    assert events[0].duration == pytest.approx(secs(40), abs=secs(1))


@pytest.mark.parametrize("fps", [30.0, 10.0])
def test_same_behaviour_at_low_frame_rate(fps):
    """A 1.5 s sign, a pause, then hands down: one word at both 30 fps and 10 fps."""
    clf = FakeClassifier()
    rec = SignRecognizer(clf, RecognizerConfig())
    n_sign = int(1.5 * fps)
    sign = fake_sequence(n_sign)
    rest = fake_sequence(int(0.5 * fps), hands=False)
    events = feed(rec, np.concatenate([sign, rest]), fps=fps)
    assert len(events) == 1 and events[0].word == "hello"
    assert events[0].duration == pytest.approx(1.5, abs=0.15)


def test_clear_and_undo():
    rec = SignRecognizer(FakeClassifier())
    rec.words = ["a", "b"]
    rec.undo()
    assert rec.words == ["a"]
    rec.clear()
    assert rec.sentence == ""
