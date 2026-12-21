import json

import numpy as np
import pandas as pd

from letstalk.data.packed import main as pack_main
from letstalk.data.stats import main as stats_main, report, suggest_seq_len
from tests.helpers import fake_sequence


def make_dataset_with_gaps(root):
    """Clips of 10, 20, 30 frames; the last 5 frames of each have no hands."""
    (root / "landmarks").mkdir(parents=True)
    rows = []
    for i, t in enumerate([10, 20, 30]):
        seq = fake_sequence(t, seed=i)
        seq[-5:, :489] = np.nan  # face + left hand gone
        seq[-5:, 522:] = np.nan  # right hand gone
        np.save(root / f"landmarks/{i}.npy", seq)
        rows.append({"path": f"landmarks/{i}.npy", "sign": "ab"[i % 2], "signer": str(i)})
    pd.DataFrame(rows).to_csv(root / "index.csv", index=False)
    (root / "labels.json").write_text(json.dumps({"a": 0, "b": 1}))
    return root


def test_counts_hand_frames_not_raw_frames(tmp_path):
    r = report(make_dataset_with_gaps(tmp_path / "d"))
    assert r["clips"] == 3 and r["signs"] == 2 and r["signers"] == 3
    assert r["raw_frames"]["max"] == 30
    assert r["hand_frames"]["max"] == 25
    assert r["hand_frames"]["p50"] == 15


def test_packed_and_files_agree(tmp_path):
    files = make_dataset_with_gaps(tmp_path / "d")
    pack_main(["--src", str(files), "--out", str(tmp_path / "p")])
    assert report(files) == report(tmp_path / "p")


def test_suggest_seq_len():
    assert suggest_seq_len(np.array([5, 6, 7])) == 32  # floor
    assert suggest_seq_len(np.full(10, 40)) == 48  # rounded up to a multiple of 16
    assert suggest_seq_len(np.full(10, 64)) == 64
    assert suggest_seq_len(np.full(10, 500)) == 128  # ceiling


def test_cli_writes_json(tmp_path, capsys):
    data = make_dataset_with_gaps(tmp_path / "d")
    stats_main(["--data", str(data), "--json", str(tmp_path / "r.json")])
    assert "suggested --seq-len 32" in capsys.readouterr().out
    assert json.loads((tmp_path / "r.json").read_text())["clips"] == 3
