import json

import numpy as np
import pandas as pd
import pytest

from letstalk import evaluate, landmarks as lm, train
from letstalk.data import combine as cb
from letstalk.data import load_index, signer_split
from letstalk.data.packed import write_packed
from letstalk.features import mirror
from tests.helpers import fake_sequence

SIGNS = ["TV", "after", "yes"]
# The 144 points of the real PopSign file that matter here: ours without the chin, plus some others.
POINTS = [185, 40] + [int(p) for p in lm.SELECTED if p != 152]


def clip(seed, t=16):
    """A clip with its own hand movement and a chin that follows the rest of the face."""
    rng = np.random.default_rng(seed)
    f = fake_sequence(t, seed=1)[:, lm.SELECTED, :2]
    path = np.cumsum(rng.normal(0, 0.03, (t, 1, 2)), axis=0)
    f[:, lm.SEL_LEFT_HAND] = np.nan
    f[:, lm.SEL_RIGHT_HAND] = 0.5 + rng.uniform(-0.1, 0.1, (1, 21, 2)) + path
    face = np.random.default_rng(5).uniform(-0.1, 0.1, (10, 2)) + rng.normal(0, 0.01, (t, 10, 2))
    face[:, 1] = 2 * face[:, 5] - face[:, 0] + [0, 0.1]
    f[:, cb.FACE] = face + [0.5, 0.3]
    return f.astype(np.float32)


@pytest.fixture
def sources(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "MIN_LINKS", 4)
    monkeypatch.setattr(cb, "check_compatible", lambda a, b: None)  # random bodies have no real proportions
    signers = [str(100 + i) for i in range(8)]
    items = [(SIGNS[k % 3], s) for s in signers for k in range(9)]
    clips = [clip(i) for i in range(len(items))]
    labels = {s: i for i, s in enumerate(SIGNS)}
    write_packed(tmp_path / "islr", items, lambda i: clips[i], labels)
    df, _ = load_index(tmp_path / "islr")
    old_test = signer_split(df)[1]["signer"].unique()[0]
    others = [s for s in signers if s != old_test]

    # PopSign: the old test signer (in PopSign's train set), two more ISLR people, and strangers.
    people = {"4a.1": (old_test, "train"), "4a.2": (others[0], "train"), "4a.3": (others[1], "test"),
              "4a.4": (None, "train"), "4a.5": (None, "val"), "4a.6": (None, "test")}
    rng, frames, rows, pos = np.random.default_rng(0), [], [], 0
    for pid, (who, split) in people.items():
        for k in range(9):
            i = signers.index(who) * 9 + k if who else 1000 + len(rows)
            c = clips[i] if who else clip(i)
            block = np.full((len(c), len(POINTS), 2), 0.4, np.float32)
            block[:, 2:] = np.delete(c, cb.CHIN, axis=1) + rng.normal(0, 0.001, (len(c), 58, 2))
            frames.append(block)
            rows.append({"path": "x.npy", "participant_id": pid, "sign": SIGNS[k % 3], "label": k % 3,
                         "offset": pos, "length": len(c), "split": split})
            pos += len(c)
    pop = tmp_path / "pop"
    pop.mkdir()
    np.save(pop / "landmarks.npy", np.concatenate(frames))
    pd.DataFrame(rows).to_csv(pop / "meta.csv", index=False)
    (pop / "selected_landmarks.json").write_text(json.dumps({"selected": POINTS}))
    return tmp_path, old_test, others


def test_no_person_is_in_train_and_in_a_test_set(sources):
    root, old_test, others = sources
    report = cb.combine(root / "islr", root / "pop", root / "all")
    df, labels = load_index(root / "all")
    assert report["links"] == {f"islr:{old_test}": {"popsign:4a.1": 9}, f"islr:{others[0]}": {"popsign:4a.2": 9},
                               f"islr:{others[1]}": {"popsign:4a.3": 9}}
    groups = {k: set(g["signer"]) for k, g in df.groupby("split")}
    assert groups["test_islr"] == {f"islr:{old_test}"}
    assert groups["val"] == {"popsign:4a.5"} and groups["test"] == {"popsign:4a.3", "popsign:4a.6"}
    # 4a.1 is the old test signer; others[1] is a PopSign test signer; others[0]'s clips are all copies of 4a.2's.
    assert groups["train"] == {"popsign:4a.2", "popsign:4a.4"} | {f"islr:{s}" for s in others[2:]}
    train_df, val_df = signer_split(df)
    assert set(train_df["split"]) == {"train"} and set(val_df["split"]) == {"val"}


def test_frames_are_the_right_ones_and_chin_is_estimated(sources):
    root, old_test, _ = sources
    cb.combine(root / "islr", root / "pop", root / "all")
    df, _ = load_index(root / "all")
    frames, islr = np.load(root / "all/frames.npy"), np.load(root / "islr/frames.npy")
    a, _ = load_index(root / "islr")
    old = a[a["signer"] == old_test].iloc[0]
    new = df[df["split"] == "test_islr"].iloc[0]
    np.testing.assert_array_equal(frames[new["start"]: new["start"] + new["length"]],
                                  islr[old["start"]: old["start"] + old["length"]])
    raw = np.load(root / "pop/landmarks.npy")
    first = df[df["signer"] == "popsign:4a.2"].iloc[0]  # person 2's first clip follows person 1's nine
    got = frames[first["start"]: first["start"] + first["length"]]
    np.testing.assert_allclose(np.delete(got, cb.CHIN, axis=1), raw[9 * 16: 10 * 16, 2:], atol=1e-6)
    face = got[:, cb.FACE]
    np.testing.assert_allclose(face[:, 1], 2 * face[:, 5] - face[:, 0] + [0.0, 0.1], atol=0.02)


def test_signature_ignores_position_size_and_side():
    c = clip(3)
    s = cb.signature(c)
    np.testing.assert_allclose(cb.signature(mirror(c * 2 + 0.3)), s, atol=1e-4)
    assert np.sqrt(((cb.signature(clip(4)) - s) ** 2).mean()) > 5 * cb.SAME_CLIP
    assert cb.signature(c[:4]) is None


def test_stops_when_nobody_matches_or_units_differ(sources, monkeypatch):
    root = sources[0]
    monkeypatch.setattr(cb, "SAME_CLIP", 0.0)
    monkeypatch.setattr(cb, "match_clips", lambda a, *_: np.full(len(a), -1))
    with pytest.raises(SystemExit, match="No person"):
        cb.combine(root / "islr", root / "pop", root / "all")
    assert not (root / "all/meta.json").exists()
    monkeypatch.undo()
    with pytest.raises(SystemExit, match="don't agree"):
        cb.check_compatible({"palm_length": 0.3}, {"palm_length": 1.0})
    cb.check_compatible({"palm_length": 0.3}, {"palm_length": 0.33})


def test_train_and_score_each_split(sources):
    root = sources[0]
    cb.combine(root / "islr", root / "pop", root / "all")
    ckpt = root / "m.pt"
    train.main(["--data", str(root / "all"), "--epochs", "1", "--batch-size", "8", "--seq-len", "16",
                "--workers", "0", "--out", str(ckpt)])
    for split, n in [(None, 9), ("test", 18), ("test_islr", 9)]:
        r = evaluate.evaluate(ckpt, root / "all", root / f"r{split}", latency_clips=2, split=split)
        assert r["clips"] == n and r["split"] == (split or "val")
