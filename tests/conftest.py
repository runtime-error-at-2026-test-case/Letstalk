import json

import numpy as np
import pandas as pd
import pytest

from letstalk import train
from tests.helpers import fake_sequence


def make_tiny_dataset(root):
    (root / "landmarks").mkdir(parents=True)
    rows = []
    for i in range(24):
        sign = ["hello", "thanks", "yes"][i % 3]
        np.save(root / f"landmarks/{i}.npy", fake_sequence(20 + i, seed=i % 3))
        rows.append({"path": f"landmarks/{i}.npy", "sign": sign, "signer": str(i % 6)})
    pd.DataFrame(rows).to_csv(root / "index.csv", index=False)
    (root / "labels.json").write_text(json.dumps({"hello": 0, "thanks": 1, "yes": 2}))
    return root


@pytest.fixture
def tiny_dataset(tmp_path):
    return make_tiny_dataset(tmp_path / "data")


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    """A cnn_transformer trained for 2 epochs on the tiny synthetic dataset."""
    root = tmp_path_factory.mktemp("ckpt")
    data = make_tiny_dataset(root / "data")
    ckpt = root / "model.pt"
    train.main(["--data", str(data), "--model", "cnn_transformer", "--epochs", "2", "--batch-size", "8",
                "--seq-len", "32", "--workers", "0", "--out", str(ckpt)])
    return ckpt
