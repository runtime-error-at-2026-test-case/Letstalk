"""train.py options used on Colab: --limit (quick bug check) and --resume (after a disconnect)."""

import json

import pytest
import torch

from letstalk import train

ARGS = ["--model", "lstm", "--batch-size", "8", "--seq-len", "16", "--workers", "0"]


def run(data, out, *extra):
    train.main(["--data", str(data), "--out", str(out), *ARGS, *extra])


def test_limit_uses_a_subset(tiny_dataset, tmp_path, capsys):
    run(tiny_dataset, tmp_path / "m.pt", "--epochs", "1", "--limit", "12")
    first = capsys.readouterr().out.splitlines()[0]  # "3 signs | train X | val Y | device cpu"
    n_train, n_val = (int(part.split()[1]) for part in first.split("|")[1:3])
    assert n_train + n_val == 12


def test_resume_continues_after_interruption(tiny_dataset, tmp_path, monkeypatch, capsys):
    out = tmp_path / "m.pt"
    real_evaluate, calls = train.evaluate, []

    def dies_in_epoch_3(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt  # e.g. Colab disconnecting mid-epoch
        return real_evaluate(*a, **k)

    monkeypatch.setattr(train, "evaluate", dies_in_epoch_3)
    with pytest.raises(KeyboardInterrupt):
        run(tiny_dataset, out, "--epochs", "4")
    state = torch.load(train.last_path(out), weights_only=False)
    assert state["epoch"] == 2 and len(state["history"]) == 2

    monkeypatch.setattr(train, "evaluate", real_evaluate)
    capsys.readouterr()
    run(tiny_dataset, out, "--epochs", "4", "--resume")
    printed = capsys.readouterr().out
    assert "resumed after epoch 2" in printed and "epoch   1 " not in printed
    history = json.loads(out.with_suffix(".history.json").read_text())
    assert [h["epoch"] for h in history] == [1, 2, 3, 4]
    assert torch.load(out, weights_only=False)["train_args"]["epochs"] == 4


def test_resume_refuses_changed_arguments(tiny_dataset, tmp_path):
    out = tmp_path / "m.pt"
    run(tiny_dataset, out, "--epochs", "1")
    with pytest.raises(SystemExit, match="epochs"):
        run(tiny_dataset, out, "--epochs", "2", "--resume")


def test_resume_without_state_starts_fresh(tiny_dataset, tmp_path, capsys):
    run(tiny_dataset, tmp_path / "m.pt", "--epochs", "1", "--resume")
    assert "starting from scratch" in capsys.readouterr().out
