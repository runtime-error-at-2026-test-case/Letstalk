import pytest
import torch

from letstalk.features import FeatureConfig
from letstalk.models import build_model

CFG = FeatureConfig(seq_len=32)


@pytest.mark.parametrize("name", ["lstm", "cnn_transformer"])
def test_forward_shapes_and_padding(name):
    model = build_model(name, CFG.n_features, num_classes=7).eval()
    x = torch.randn(3, CFG.seq_len, CFG.n_features)
    mask = torch.ones(3, CFG.seq_len, dtype=torch.bool)
    mask[1, 10:] = False
    mask[2, :] = False  # fully empty sequence must not produce NaN
    out = model(x, mask)
    assert out.shape == (3, 7)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", ["lstm", "cnn_transformer"])
def test_padding_does_not_change_prediction(name):
    torch.manual_seed(0)
    model = build_model(name, CFG.n_features, num_classes=5).eval()
    x = torch.randn(1, CFG.seq_len, CFG.n_features)
    mask = torch.zeros(1, CFG.seq_len, dtype=torch.bool)
    mask[0, :12] = True
    x2 = x.clone()
    x2[0, 12:] = 99.0  # garbage in padded frames
    with torch.no_grad():
        torch.testing.assert_close(model(x, mask), model(x2, mask), atol=1e-4, rtol=1e-4)


def test_unknown_model_name():
    with pytest.raises(ValueError):
        build_model("nope", 10, 2)


@pytest.mark.parametrize("name", ["lstm", "cnn_transformer"])
def test_forward_is_head_of_embed(name):
    model = build_model(name, CFG.n_features, num_classes=4).eval()
    x = torch.randn(2, CFG.seq_len, CFG.n_features)
    mask = torch.ones(2, CFG.seq_len, dtype=torch.bool)
    with torch.no_grad():
        torch.testing.assert_close(model(x, mask), model.head(model.embed(x, mask)))


@pytest.mark.parametrize("name", ["lstm", "cnn_transformer"])
@pytest.mark.parametrize("seq_len", [32, 128])  # the range data.stats can suggest
def test_every_suggested_seq_len_works(name, seq_len):
    cfg = FeatureConfig(seq_len=seq_len)
    model = build_model(name, cfg.n_features, num_classes=4)
    x = torch.randn(2, seq_len, cfg.n_features)
    out = model(x, torch.ones(2, seq_len, dtype=torch.bool))
    out.sum().backward()
    assert out.shape == (2, 4) and torch.isfinite(out).all()
