"""End-to-end: tiny synthetic dataset -> train 2 epochs -> checkpoint -> Predictor."""

import json

import numpy as np
import pandas as pd
import pytest

from letstalk import train
from letstalk.checkpoint import Predictor
from letstalk.data.prepare_islr import load_parquet
from letstalk import landmarks as lm
from tests.helpers import fake_sequence


@pytest.fixture
def tiny_dataset(tmp_path):
    (tmp_path / "landmarks").mkdir()
    rows = []
    for i in range(24):
        sign = ["hello", "thanks", "yes"][i % 3]
        np.save(tmp_path / f"landmarks/{i}.npy", fake_sequence(20 + i, seed=i % 3))
        rows.append({"path": f"landmarks/{i}.npy", "sign": sign, "signer": str(i % 6)})
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    (tmp_path / "labels.json").write_text(json.dumps({"hello": 0, "thanks": 1, "yes": 2}))
    return tmp_path


@pytest.mark.parametrize("model", ["lstm", "cnn_transformer"])
def test_train_and_predict(tiny_dataset, tmp_path, model):
    ckpt = tmp_path / f"{model}.pt"
    train.main(["--data", str(tiny_dataset), "--model", model, "--epochs", "2", "--batch-size", "8",
                "--seq-len", "32", "--workers", "0", "--out", str(ckpt)])
    assert ckpt.exists()
    pred = Predictor(ckpt)
    top = pred.predict(fake_sequence(25), top_k=3)
    assert len(top) == 3
    assert {s for s, _ in top} == {"hello", "thanks", "yes"}
    assert abs(sum(p for _, p in top) - 1) < 1e-4


def test_load_islr_parquet(tmp_path):
    t = 4
    seq = fake_sequence(t)
    types = ["face"] * lm.N_FACE + ["left_hand"] * lm.N_HAND + ["pose"] * lm.N_POSE + ["right_hand"] * lm.N_HAND
    df = pd.DataFrame({
        "frame": np.repeat(np.arange(t), lm.N_LANDMARKS),
        "type": types * t,
        "x": seq[..., 0].ravel(), "y": seq[..., 1].ravel(), "z": seq[..., 2].ravel(),
    })
    df.to_parquet(tmp_path / "x.parquet")
    out = load_parquet(tmp_path / "x.parquet")
    np.testing.assert_array_equal(out, seq)
