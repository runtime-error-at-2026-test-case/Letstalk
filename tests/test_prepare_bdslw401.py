"""BdSLW401: clips are found by name, split by signer, and a long run can pause and continue."""

import numpy as np
import pandas as pd
import pytest

from letstalk import landmarks as lm
from letstalk.data import load_index, signer_split
from letstalk.data import prepare_bdslw401 as pb
from letstalk.data.packed import is_packed
from letstalk.data.prepare_bdslw60 import WORDS as WORDS_60


class FakeExtractor:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def fake_extract(path, extractor, every_nth=1):
    """Each "video" is a text file holding its frame count."""
    n = int(path.read_text())
    if n < 0:
        raise OSError(f"cannot open video: {path}")
    return np.full((n, lm.N_LANDMARKS, 3), n, np.float32)


@pytest.fixture(autouse=True)
def no_mediapipe(monkeypatch):
    monkeypatch.setattr(pb, "HolisticExtractor", FakeExtractor)
    monkeypatch.setattr(pb, "extract_video", fake_extract)


@pytest.fixture
def src(tmp_path):
    """Front/<authors' split>/W###S##F_NN.mp4, as in the authors' code."""
    root, n = tmp_path / "raw", 3
    for word in (1, 13, 400):  # 400 is not one of the 100 words
        for s, folder in ((1, "train"), (1, "val"), (4, "test"), (5, "train"), (8, "test")):
            for view, code in (("Front", "F"), ("Lateral", "L")):
                d = root / view / folder
                d.mkdir(parents=True, exist_ok=True)
                (d / f"W{word:03d}S{s:02d}{code}_{1 + (folder == 'val'):02d}.mp4").write_text(str(n))
                n += 1
    return root


def run(src, out, *extra):
    pb.main(["--src", str(src), "--out", str(out), "--shard-size", "4", *extra])


def test_front_clips_of_chosen_words_split_by_signer(src, tmp_path):
    out = tmp_path / "out"
    run(src, out, "--workers", "2")
    df, labels = load_index(out)
    assert len(df) == 10 and set(df["view"]) == {"F"}
    assert labels == {pb.WORDS[1]: 0, pb.WORDS[13]: 1}
    # The authors' "val" clips are of training signers, so they are training clips here.
    assert dict(zip(df["signer"], df["split"])) == {"S01": "train", "S04": "test", "S05": "val", "S08": "test"}
    assert set(signer_split(df)[1]["signer"]) == {"S05"}
    frames = np.load(out / "frames.npy")
    for r in df.itertuples():
        assert (frames[r.start : r.start + r.length] == r.length).all()


def test_both_views(src, tmp_path):
    run(src, tmp_path / "out", "--view", "both")
    assert pd.read_csv(tmp_path / "out/index.csv")["view"].value_counts().to_dict() == {"F": 10, "L": 10}


def test_pause_and_continue(src, tmp_path, capsys):
    out = tmp_path / "out"
    run(src, out, "--max-minutes", "0")
    assert "PAUSED" in capsys.readouterr().out and not is_packed(out)
    done = len(list((out / "shards").glob("part_*.npz")))
    assert done == 1  # always makes some progress
    run(src, out)
    assert is_packed(out) and len(pd.read_csv(out / "index.csv")) == 10


def test_broken_videos_and_odd_names_are_counted(src, tmp_path, capsys):
    (src / "Front/train/W001S01F_01.mp4").write_text("-1")
    (src / "Front/train/copy of W001S01F_01.mp4").write_text("5")
    run(src, tmp_path / "out")
    printed = capsys.readouterr().out
    assert "1 unreadable" in printed and "1 other file names" in printed
    df = pd.read_csv(tmp_path / "out/index.csv")
    assert len(df) == 9 and (df["length"] > 0).all()


def test_wrong_folder_and_missing_test_signer_stop_the_run(src, tmp_path):
    (tmp_path / "something").mkdir()
    with pytest.raises(SystemExit, match="W001S01F_01"):
        run(tmp_path / "something", tmp_path / "o1")
    for f in src.rglob("*S08*"):
        f.unlink()
    with pytest.raises(SystemExit, match="S08"):
        run(src, tmp_path / "o2")


def test_words():
    assert len(pb.WORDS) == len(set(pb.WORDS.values())) == 100
    assert WORDS_60.items() <= pb.WORDS.items()
