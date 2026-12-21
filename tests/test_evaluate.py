import json

import numpy as np
import pandas as pd
import pytest
import torch

from letstalk import evaluate as ev
from letstalk import train
from letstalk.data import load_index, signer_split


def test_accuracy_tables_by_hand():
    classes = ["a", "b", "c"]
    y = np.array([0, 0, 0, 1, 1, 2])
    top5 = np.array([[0, 1, 2], [0, 1, 2], [1, 0, 2], [1, 0, 2], [2, 1, 0], [2, 0, 1]])
    summary, per_sign, confusions, conf = ev.accuracy_tables(top5, y, classes)
    assert summary["top1"] == pytest.approx(4 / 6)
    assert summary["top5"] == 1.0
    assert conf.tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    row = per_sign.set_index("sign")
    assert row.loc["a", "top1"] == pytest.approx(2 / 3) and row.loc["a", "most_confused_with"] == "b"
    assert row.loc["c", "most_confused_with"] == ""  # never wrong
    assert per_sign["sign"].iloc[0] == "b"  # worst first (50%)
    assert set(zip(confusions["true"], confusions["predicted"])) == {("a", "b"), ("b", "c")}
    assert summary["signs_below_50pct"] == 0  # b is exactly 50%


def test_similarity_threshold_separates_clusters():
    rng = np.random.default_rng(0)
    centres = np.eye(4, 16)
    y = np.repeat(np.arange(4), 25)
    e = centres[y] + rng.normal(0, 0.05, (100, 16))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    s = ev.similarity_stats(e, y)
    assert s["same_sign"]["p50"] > 0.9 > s["different_sign"]["p99"]
    assert s["same_sign"]["p5"] > s["suggested_threshold"]
    assert s["same_sign_pairs_above_threshold"] > 0.95


def test_held_out_matches_training_split(tiny_checkpoint, tmp_path):
    data = tiny_checkpoint.parent / "data"
    ckpt = torch.load(tiny_checkpoint, weights_only=False)
    df, labels = load_index(data)
    _, expected = signer_split(df, 0.15, 42)
    got = ev.held_out(data, ckpt, labels)
    assert sorted(got["signer"].unique()) == sorted(expected["signer"].unique())
    assert len(got) == len(expected)


def test_held_out_respects_limit(tiny_dataset, tmp_path):
    ckpt_path = tmp_path / "m.pt"
    train.main(["--data", str(tiny_dataset), "--model", "lstm", "--epochs", "1", "--batch-size", "8",
                "--seq-len", "16", "--workers", "0", "--limit", "18", "--out", str(ckpt_path)])
    ckpt = torch.load(ckpt_path, weights_only=False)
    df, labels = load_index(tiny_dataset)
    _, expected = signer_split(df.sample(n=18, random_state=42).reset_index(drop=True), 0.15, 42)
    assert len(ev.held_out(tiny_dataset, ckpt, labels)) == len(expected)


def test_cli_end_to_end(tiny_checkpoint, tmp_path, capsys):
    out = tmp_path / "report"
    ev.main(["--model", str(tiny_checkpoint), "--data", str(tiny_checkpoint.parent / "data"),
             "--out", str(out), "--latency-clips", "5"])
    printed = capsys.readouterr().out
    assert "unseen signers" in printed and "ms/sign" in printed
    r = json.loads((out / "report.json").read_text())
    assert 0 <= r["top1"] <= r["top5"] <= 1
    assert r["parameters"] > 0 and r["cpu_latency"]["total_ms_median"] > 0
    per_sign = pd.read_csv(out / "per_sign.csv")
    assert len(per_sign) == 3 and set(per_sign.columns) >= {"sign", "clips", "top1", "top5"}
    conf = np.load(out / "confusion.npy")
    assert conf.shape == (3, 3) and conf.sum() == r["clips"]
    assert (out / "confusion.png").exists()


def test_refuses_dataset_with_other_signs(tiny_checkpoint, tmp_path):
    data = tmp_path / "other"
    data.mkdir()
    (data / "labels.json").write_text(json.dumps({"x": 0}))
    pd.DataFrame({"path": [], "sign": [], "signer": []}).to_csv(data / "index.csv", index=False)
    with pytest.raises(SystemExit, match="differs"):
        ev.evaluate(tiny_checkpoint, data, tmp_path / "r")
