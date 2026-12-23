"""extract_videos: parallel workers give exactly the same dataset as one process."""

import json

import numpy as np
import pandas as pd
import pytest

from letstalk import landmarks as lm
from letstalk.data import extract_videos as ev
from letstalk.data.packed import is_packed


class FakeExtractor:
    """Stands in for MediaPipe; must be importable by spawned worker processes."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def fake_extract(path, extractor, every_nth=1):
    """Each "video" is a text file holding its frame count; frames are filled with that number."""
    n = int(path.read_text())
    if n < 0:
        raise OSError(f"cannot open video: {path}")
    return np.full((n, lm.N_LANDMARKS, 3), n, np.float32)[::every_nth]


@pytest.fixture
def videos(tmp_path):
    src, n = tmp_path / "raw", 3
    for sign in ["আমি", "তুমি"]:
        (src / sign).mkdir(parents=True)
        for k in range(5):
            (src / sign / f"U{k // 3 + 1}W1_{k}.mp4").write_text(str(n))
            n += 1
    return src


@pytest.fixture(autouse=True)
def no_mediapipe(monkeypatch):
    monkeypatch.setattr(ev, "HolisticExtractor", FakeExtractor)
    monkeypatch.setattr(ev, "extract_video", fake_extract)


def run(src, out, *extra):
    ev.main(["--src", str(src), "--out", str(out), "--signer-regex", r"^(U\d+)", "--shard-size", "4", *extra])


def test_two_workers_match_one(videos, tmp_path):
    run(videos, tmp_path / "one")
    run(videos, tmp_path / "two", "--workers", "2")
    assert is_packed(tmp_path / "two")
    np.testing.assert_array_equal(np.load(tmp_path / "one/frames.npy"), np.load(tmp_path / "two/frames.npy"))
    for name in ("index.csv", "labels.json"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()
    df = pd.read_csv(tmp_path / "two/index.csv")
    assert df["length"].tolist() == list(range(3, 13))  # order kept: clip i is video i
    assert set(df["signer"]) == {"U1", "U2"}
    assert set(json.loads((tmp_path / "two/labels.json").read_text(encoding="utf-8"))) == {"আমি", "তুমি"}


def test_parallel_run_resumes_after_a_failure(videos, tmp_path):
    bad = sorted((videos / "তুমি").iterdir())[-1]  # last video, in the last shard
    good = bad.read_text()
    bad.write_text("-1")
    with pytest.raises(OSError, match="cannot open video"):
        run(videos, tmp_path / "out", "--workers", "2")
    first = tmp_path / "out/shards/part_00000.npz"
    assert first.exists() and not is_packed(tmp_path / "out")
    stamp = first.stat().st_mtime_ns
    # A finished shard must be reused, so its videos are no longer read.
    for v in sorted((videos / "আমি").iterdir())[:4]:
        v.write_text("-1")
    bad.write_text(good)
    assert first.stat().st_mtime_ns == stamp
    run(videos, tmp_path / "out", "--workers", "2")
    assert pd.read_csv(tmp_path / "out/index.csv")["length"].tolist() == list(range(3, 13))


def test_workers_need_the_packed_format(videos, tmp_path):
    with pytest.raises(SystemExit):
        run(videos, tmp_path / "out", "--workers", "2", "--format", "files")
