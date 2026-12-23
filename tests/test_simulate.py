"""letstalk.simulate: dataset clips streamed through the live segmenter."""

import json

import numpy as np
import pytest

from letstalk import landmarks as lm
from letstalk import simulate as sim
from letstalk.data.packed import to_selected
from letstalk.realtime.recognizer import RecognizerConfig
from tests.helpers import fake_sequence


def clip_with_gap(gap):
    """A 1 s sign whose hands are not detected for ``gap`` frames in the middle (30 fps)."""
    seq = fake_sequence(30)
    hands = np.concatenate([lm.LEFT_HAND, lm.RIGHT_HAND])
    seq[np.ix_(np.arange(12, 12 + gap), hands)] = np.nan
    return seq


def classify_as(word, conf=0.9):
    return lambda frames: [(word, conf)]


def test_expand_restores_the_selected_points():
    sel = to_selected(fake_sequence(4))
    full = sim.expand(sel)
    assert full.shape == (4, lm.N_LANDMARKS, 3)
    np.testing.assert_array_equal(to_selected(full), sel)


def test_long_gap_splits_a_sign_unless_rest_duration_is_longer():
    clip = to_selected(clip_with_gap(10))  # 0.33 s without hands
    cfg = dict(min_duration=0.2, still_duration=9)
    split = sim.stream(clip, classify_as("a"), RecognizerConfig(rest_duration=0.2, **cfg))
    whole = sim.stream(clip, classify_as("a"), RecognizerConfig(rest_duration=0.6, **cfg))
    assert len(split) == 2
    assert len(whole) == 1 and whole[0].n_frames == 30


def test_stream_at_half_the_frame_rate_keeps_the_duration():
    clip = to_selected(fake_sequence(30))
    events = sim.stream(clip, classify_as("a"), RecognizerConfig(still_duration=9), stride=2)
    assert len(events) == 1
    assert events[0].n_frames == 15 and events[0].duration == pytest.approx(28 / 30)


def test_score_counts_outcomes_by_hand():
    E = sim.Event
    ev = lambda w: E(w, 0.9, [], 10, 1.0)
    results = [
        ("a", [ev("a")]),            # exactly right
        ("a", [ev("a"), ev("b")]),   # split, with a wrong extra word
        ("b", [ev(None)]),           # not sure
        ("b", []),                   # nothing recognised
    ]
    s = sim.score(results)
    assert s == {"exact": 0.25, "wrong_words_per_sign": 0.25, "split": 0.25, "no_segment": 0.25}


def test_cli_writes_a_row_per_setting(tiny_checkpoint, tmp_path):
    out = tmp_path / "sim.json"
    sim.main(["--model", str(tiny_checkpoint), "--data", str(tiny_checkpoint.parent / "data"), "--clips", "3",
              "--rest-duration", "0.2", "0.5", "--out", str(out)])
    rows = json.loads(out.read_text())["rows"]
    assert [r["rest_duration"] for r in rows] == [0.2, 0.5]
    assert all(0 <= r["exact"] <= 1 for r in rows)
