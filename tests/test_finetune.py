import pandas as pd
import pytest
import torch

from letstalk import finetune as ft
from letstalk.checkpoint import Predictor
from letstalk.memory import CorrectionMemory
from tests.conftest import make_tiny_dataset
from tests.helpers import fake_sequence


@pytest.fixture
def setup(tiny_checkpoint, tmp_path):
    data = make_tiny_dataset(tmp_path / "data")
    memory = CorrectionMemory(tmp_path / "user_data/me/en", Predictor(tiny_checkpoint).embed)
    for i in range(4):
        memory.add(fake_sequence(20 + i, seed=50), "my name", "hello")
    memory.add(fake_sequence(20, seed=1), "thanks", "yes")
    args = ["--user", "me", "--model", str(tiny_checkpoint), "--data", str(data), "--user-data", str(tmp_path / "user_data"),
            "--out", str(tmp_path / "me.pt")]
    return args, tiny_checkpoint, tmp_path / "me.pt"


def test_learns_a_new_word_and_keeps_the_old_outputs(setup, capsys):
    args, original, out = setup
    stamp = original.read_bytes()
    ft.main([*args, "--epochs", "12", "--lr", "2e-3", "--share", "0.5", "--max-drop", "1"])
    printed = capsys.readouterr().out
    assert "5 corrections of 2 words (1 new), 1 kept for testing" in printed
    new = Predictor(out)
    assert new.classes == ["hello", "thanks", "yes", "my name"]
    assert new.predict(fake_sequence(23, seed=50))[0][0] == "my name"
    assert original.read_bytes() == stamp


def test_not_saved_when_other_signs_are_forgotten(setup, capsys, monkeypatch):
    args, _, out = setup
    results = iter([0.9, 0.5, 0.5, 0.8, 1.0, 1.0])  # others, test, train: before, then after
    monkeypatch.setattr(ft, "evaluate", lambda *a: {"top1": next(results)})
    ft.main([*args, "--epochs", "1"])
    assert "NOT SAVED" in capsys.readouterr().out and not out.exists()


def test_growing_the_classifier_keeps_predictions(tiny_checkpoint):
    from letstalk.features import FeatureConfig
    from letstalk.models import build_model

    ckpt = torch.load(tiny_checkpoint, weights_only=False)
    n = FeatureConfig(**ckpt["feature_config"]).n_features
    small, big = (build_model(ckpt["model_name"], n, k) for k in (3, 5))
    small.load_state_dict(ckpt["state_dict"])
    ft.grow_classifier(ckpt["state_dict"], big)
    x, mask = torch.randn(2, 32, n), torch.ones(2, 32, dtype=torch.bool)
    torch.testing.assert_close(big.eval()(x, mask)[:, :3], small.eval()(x, mask))


def test_holdout_needs_three_clips():
    df = pd.DataFrame({"path": list("abcde"), "label": ["x", "x", "y", "x", "y"]})
    train, test = ft.hold_out_newest(df)
    assert test["path"].tolist() == ["d"] and train["path"].tolist() == ["a", "b", "c", "e"]


def test_clear_errors(setup, tmp_path):
    args, original, _ = setup
    with pytest.raises(SystemExit, match="no corrections"):
        ft.main([*args[:1], "nobody", *args[2:]])
    with pytest.raises(SystemExit, match="never overwritten"):
        ft.main([*args[:-1], str(original)])
