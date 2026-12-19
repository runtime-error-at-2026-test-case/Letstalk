"""Packed dataset format: same features as per-file datasets, resumable, readable from the ISLR zip."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from letstalk import landmarks as lm
from letstalk import train
from letstalk.data import LandmarkDataset, load_index
from letstalk.data.packed import is_packed, main as pack_main, write_packed
from letstalk.data.prepare_islr import main as islr_main
from letstalk.features import FeatureConfig, preprocess, select_points
from tests.helpers import fake_sequence

CFG = FeatureConfig(seq_len=32)


def all_features(root):
    df, _ = load_index(root)
    ds = LandmarkDataset(root, df, CFG)
    return [ds[i] for i in range(len(ds))]


def assert_same_features(a_root, b_root):
    a, b = all_features(a_root), all_features(b_root)
    assert len(a) == len(b)
    for (xa, ma, ya), (xb, mb, yb) in zip(a, b):
        np.testing.assert_array_equal(xa.numpy(), xb.numpy())
        np.testing.assert_array_equal(ma.numpy(), mb.numpy())
        assert ya == yb


def test_select_points_accepts_packed_frames():
    seq = fake_sequence(10)
    sel = select_points(seq)
    np.testing.assert_array_equal(select_points(sel), sel)
    np.testing.assert_array_equal(preprocess(sel, CFG)[0], preprocess(seq, CFG)[0])


def test_pack_gives_identical_features(tiny_dataset, tmp_path):
    out = tmp_path / "packed"
    pack_main(["--src", str(tiny_dataset), "--out", str(out)])
    assert is_packed(out)
    assert not (out / "shards").exists()
    frames = np.load(out / "frames.npy")
    assert frames.shape[1:] == (lm.N_SELECTED, 2)
    assert_same_features(tiny_dataset, out)


def test_pack_resumes_after_interruption(tmp_path):
    seqs = [fake_sequence(5 + i, seed=i) for i in range(7)]
    items = [("a" if i % 2 else "b", str(i)) for i in range(7)]
    labels = {"a": 0, "b": 1}
    calls = []

    def flaky(i):
        calls.append(i)
        if i == 5:
            raise RuntimeError("disconnected")
        return seqs[i]

    with pytest.raises(RuntimeError):
        write_packed(tmp_path / "p", items, flaky, labels, shard_size=3)
    assert sorted((tmp_path / "p" / "shards").glob("part_*.npz"))  # first shard kept

    calls.clear()
    write_packed(tmp_path / "p", items, lambda i: (calls.append(i), seqs[i])[1], labels, shard_size=3)
    assert min(calls) == 3  # shard 0 (items 0-2) was not redone
    df = pd.read_csv(tmp_path / "p" / "index.csv")
    assert df["length"].tolist() == [len(s) for s in seqs]
    frames = np.load(tmp_path / "p" / "frames.npy")
    for s, (start, n) in zip(seqs, zip(df["start"], df["length"])):
        np.testing.assert_array_equal(frames[start : start + n], select_points(s))


def make_islr_zip(path, n=6):
    """A miniature asl-signs.zip with the competition's file layout."""
    types = ["face"] * lm.N_FACE + ["left_hand"] * lm.N_HAND + ["pose"] * lm.N_POSE + ["right_hand"] * lm.N_HAND
    rows = []
    with zipfile.ZipFile(path, "w") as z:
        for i in range(n):
            t = 6 + i
            seq = fake_sequence(t, seed=i % 2)
            df = pd.DataFrame({
                "frame": np.repeat(np.arange(t), lm.N_LANDMARKS), "type": types * t,
                "x": seq[..., 0].ravel(), "y": seq[..., 1].ravel(), "z": seq[..., 2].ravel(),
            })
            rel = f"train_landmark_files/{100 + i % 3}/{i}.parquet"
            z.writestr(rel, df.to_parquet())
            rows.append({"path": rel, "participant_id": 100 + i % 3, "sequence_id": i, "sign": ["go", "up"][i % 2]})
        z.writestr("train.csv", pd.DataFrame(rows).to_csv(index=False))
        z.writestr("sign_to_prediction_index_map.json", json.dumps({"go": 0, "up": 1}))
    return path


def test_prepare_islr_from_zip_packed_matches_files(tmp_path):
    src = make_islr_zip(tmp_path / "asl-signs.zip")
    islr_main(["--src", str(src), "--out", str(tmp_path / "packed")])
    islr_main(["--src", str(src), "--out", str(tmp_path / "files"), "--format", "files"])
    assert is_packed(tmp_path / "packed") and not is_packed(tmp_path / "files")
    assert_same_features(tmp_path / "files", tmp_path / "packed")


def test_train_on_packed(tiny_dataset, tmp_path):
    out = tmp_path / "packed"
    pack_main(["--src", str(tiny_dataset), "--out", str(out)])
    ckpt = tmp_path / "m.pt"
    train.main(["--data", str(out), "--epochs", "1", "--batch-size", "8", "--seq-len", "32",
                "--workers", "0", "--out", str(ckpt)])
    assert ckpt.exists()


def test_pack_refuses_shards_from_another_run(tmp_path):
    seqs = [fake_sequence(5, seed=i) for i in range(6)]
    items = [("a", str(i)) for i in range(6)]

    def stop_at_4(i):
        if i == 4:
            raise RuntimeError("stop")
        return seqs[i]

    with pytest.raises(RuntimeError):
        write_packed(tmp_path / "p", items, stop_at_4, {"a": 0}, shard_size=2)
    assert not is_packed(tmp_path / "p")  # incomplete: no meta.json yet
    with pytest.raises(SystemExit, match="different run"):
        write_packed(tmp_path / "p", items[:3], lambda i: seqs[i], {"a": 0}, shard_size=2)
