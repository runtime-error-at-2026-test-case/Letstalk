import numpy as np
import pytest

from letstalk import landmarks as lm
from letstalk.features import FeatureConfig, mirror, normalize, preprocess, resample, select_points
from tests.helpers import fake_sequence


def test_layout_constants():
    assert lm.N_LANDMARKS == 543
    assert lm.RIGHT_HAND_START == 522
    assert lm.N_SELECTED == 59
    assert len(set(lm.SELECTED.tolist())) == lm.N_SELECTED


def test_preprocess_shape_and_no_nan():
    cfg = FeatureConfig(seq_len=32)
    x, mask = preprocess(fake_sequence(50), cfg)
    assert x.shape == (32, cfg.n_features)
    assert mask.all()
    assert np.isfinite(x).all()


def test_short_sequence_is_padded_and_masked():
    cfg = FeatureConfig(seq_len=64)
    x, mask = preprocess(fake_sequence(10), cfg)
    assert mask.sum() == 10
    assert np.all(x[10:] == 0)


def test_normalize_is_translation_and_scale_invariant():
    seq = fake_sequence(20)
    moved = seq.copy()
    moved[..., :2] = moved[..., :2] * 0.5 + 0.2  # signer further away and off-centre
    a = normalize(select_points(seq))
    b = normalize(select_points(moved))
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_mirror_twice_is_identity_and_swaps_hands():
    pts = normalize(select_points(fake_sequence(5)))
    np.testing.assert_allclose(mirror(mirror(pts)), pts)
    m = mirror(pts)
    np.testing.assert_allclose(m[:, lm.SEL_LEFT_HAND, 0], -pts[:, lm.SEL_RIGHT_HAND, 0])


def test_missing_hands_and_all_nan_input():
    x, mask = preprocess(fake_sequence(20, hands=False))
    assert np.isfinite(x).all()
    empty = np.full((5, lm.N_LANDMARKS, 3), np.nan, np.float32)
    x, _ = preprocess(empty)
    assert np.isfinite(x).all()


def test_resample_handles_nan_neighbours():
    pts = np.zeros((100, 3, 2), np.float32)
    pts[50] = np.nan
    out, mask = resample(pts, 33)
    assert out.shape == (33, 3, 2) and mask.all()
    assert np.isfinite(out).all()


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        select_points(np.zeros((10, 21, 3)))


def test_overlay_renders_bangla_without_error():
    from letstalk.realtime.overlay import Overlay

    frame = np.zeros((240, 320, 3), np.uint8)
    out = Overlay(size=24).draw(frame, "আমি ভালো আছি", "status", True)
    assert out.shape == frame.shape
    assert out[-40:].any()  # caption pixels were drawn
