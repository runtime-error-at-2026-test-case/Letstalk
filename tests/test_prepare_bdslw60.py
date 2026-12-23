"""BdSLW60: trials are cut out of long recordings at exactly the annotated frames."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from letstalk import landmarks as lm
from letstalk.data import load_index, signer_split
from letstalk.data import prepare_bdslw60 as pb
from letstalk.data.packed import is_packed

N_FRAMES = 24


class BrightnessExtractor:
    """Stands in for MediaPipe: every landmark is the frame number that the test video encodes as brightness."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def reset(self):
        pass

    def __call__(self, frame, timestamp_ms):
        return np.full((lm.N_LANDMARKS, 3), round(frame.mean() / 10), np.float32)


def write_video(path):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    assert w.isOpened()
    for number in range(1, N_FRAMES + 1):
        w.write(np.full((64, 64, 3), number * 10, np.uint8))
    w.release()


def entry(*trials):
    return {"FrameRate": "30", "trials": {str(i): {"starting": a, "ending": b} for i, (a, b) in enumerate(trials)}}


@pytest.fixture
def src(tmp_path):
    root = tmp_path / "raw" / "BdSLW60"
    for word in (1, 45):
        folder = root / f"W{word}"
        folder.mkdir(parents=True)
        users = {}
        for u in (1, 4, 5, 8):
            name = f"U{u}W{word}F"
            write_video(folder / f"{name}.mp4")
            users[f"U{u}"] = {"RightHand": {name: entry((3, 7), (10, 10 + u))}}
        (folder / "output1.json").write_text(json.dumps({f"W{word}": users}))
    return tmp_path / "raw"


@pytest.fixture(autouse=True)
def no_mediapipe(monkeypatch):
    monkeypatch.setattr(pb, "HolisticExtractor", BrightnessExtractor)


def edit(src, word, fn):
    path = src / "BdSLW60" / f"W{word}" / "output1.json"
    data = json.loads(path.read_text())
    fn(data[f"W{word}"])
    path.write_text(json.dumps(data))


def test_exact_frames_labels_and_split(src, tmp_path):
    out = tmp_path / "out"
    pb.main(["--src", str(src), "--out", str(out), "--workers", "2"])
    df, labels = load_index(out)
    frames = np.load(out / "frames.npy")
    clips = [frames[r.start : r.start + r.length, 0, 0].tolist() for r in df.itertuples()]
    assert clips[:2] == [[3, 4, 5, 6, 7], [10, 11]]  # counted from 1, last frame included
    assert labels == {"বাবা": 0, "চা": 1}
    assert dict(zip(df["signer"], df["split"])) == {"U1": "train", "U4": "test", "U5": "val", "U8": "test"}
    train, val = signer_split(df)
    assert set(train["signer"]) == {"U1"} and set(val["signer"]) == {"U5"}
    assert not (out / "recordings").exists()


def test_pause_and_continue(src, tmp_path, capsys, monkeypatch):
    out = tmp_path / "out"
    args = ["--src", str(src), "--out", str(out)]
    pb.main([*args, "--max-minutes", "0"])
    assert "PAUSED" in capsys.readouterr().out and not is_packed(out)
    n = len(list((out / "recordings").glob("*.npz")))
    assert 1 <= n < 8
    pb.main(args)
    assert f"8 recordings, {n} already done" in capsys.readouterr().out
    assert is_packed(out) and len(pd.read_csv(out / "index.csv")) == 16


def test_unusable_trials_are_counted_not_hidden(src, tmp_path, capsys):
    edit(src, 1, lambda w: w["U1"]["RightHand"].update(U1W1F=entry((3, 7), (9, 2), (100, 120)), U9W1F=entry((1, 5))))
    edit(src, 45, lambda w: w["U1"].update(Unknown=w["U1"].pop("RightHand")))
    pb.main(["--src", str(src), "--out", str(tmp_path / "out")])
    printed = capsys.readouterr().out
    assert "'bad frame numbers': 1" in printed and "'video missing': 1" in printed and "unknown hand 'Unknown'\": 2" in printed
    assert "1 trials outside their video" in printed
    assert len(pd.read_csv(tmp_path / "out/index.csv")) == 13  # 16 - 2 (unknown hand) - 1 (second W1/U1 trial)


def test_wrong_folder_is_explained(tmp_path):
    (tmp_path / "something").mkdir()
    with pytest.raises(SystemExit, match="output1.json.*something"):
        pb.main(["--src", str(tmp_path), "--out", str(tmp_path / "out")])


def test_word_list():
    assert len(pb.WORDS) == len(set(pb.WORDS.values())) == 60
