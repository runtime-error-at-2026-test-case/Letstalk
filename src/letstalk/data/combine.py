"""Combine ISLR with the PopSign ASL v1.0 landmarks into one training dataset.

    python -m letstalk.data.combine --islr data/islr --popsign <folder> --out data/asl_all

``--popsign`` is the Kaggle dataset ``tait3r/popsign-asl-landmarks``: the same 250 signs as ISLR,
174,520 clips, 47 signers. It has 144 of the 543 points in ISLR's numbering, and is already mirrored so
that the signing hand is the right one.

**The same people can be in both datasets under different ids** (both were recorded for the PopSign game).
Mixing them blindly would train the model on its own test signers. So copies of the same clip are searched
for, people are linked through them, and the result has a ``split`` column that keeps them apart:

=============  ========================================================================================
``train``      PopSign train signers + ISLR signers, without anyone who is in a set below
``val``        PopSign's 8 validation signers: picks the best epoch
``test``       PopSign's 8 test signers: the final score, comparable with the PopSign paper (84.2%)
``test_islr``  the 3 ISLR signers held out for the first model: compares old and new model directly
=============  ========================================================================================

The chin (point 152) is missing from PopSign; it is estimated from the other face points with a linear fit
on ISLR, so that a missing chin doesn't tell the model which dataset a clip came from.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from letstalk import landmarks as lm
from letstalk.data.dataset import load_index, signer_split
from letstalk.data.packed import FORMAT, FRAMES_FILE, META_FILE
from letstalk.features import normalize

CHIN = int(np.flatnonzero(lm.SELECTED == 152)[0])
FACE = np.arange(2 * lm.N_HAND + len(lm.UPPER_POSE), lm.N_SELECTED)
NOSE_TIP = int(FACE[0])
OTHER_FACE = np.array([p for p in FACE if p not in (CHIN, NOSE_TIP)])

SIG_STEPS, MIN_HAND_FRAMES = 12, 6
# RMS distance between hand trajectories (scaled to unit size). On ISLR with simulated re-extraction noise,
# 0.10 finds 29% of copies and wrongly matches 0.03% of clips: weak per clip, very reliable per person.
SAME_CLIP = 0.10
# Matching clips needed to call two ids the same person. Between different people in ISLR (94,477 clips) at most
# 2 match by chance; a wrong link only costs some training data, a missed one puts a test person in training.
MIN_LINKS = 5


# ---------------------------------------------------------------- PopSign reader
def read_popsign(src: Path, labels: dict[str, int]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (index, memory-mapped landmarks, column of each of our 59 points, -1 = missing)."""
    df = pd.read_csv(src / "meta.csv", dtype={"participant_id": str, "sign": str, "split": str},
                     keep_default_na=False)
    raw = np.load(src / "landmarks.npy", mmap_mode="r")
    points = json.loads((src / "selected_landmarks.json").read_text(encoding="utf-8"))["selected"]
    if raw.ndim == 2 and raw.shape[1] % len(points) == 0:
        raw = raw.reshape(len(raw), len(points), -1)
    if raw.ndim != 3 or raw.shape[1] != len(points) or raw.shape[2] < 2:
        raise SystemExit(f"unexpected landmarks.npy shape {raw.shape} for {len(points)} points")

    where = {int(p): i for i, p in enumerate(points)}
    cols = np.array([where.get(int(p), -1) for p in lm.SELECTED])
    missing = [int(lm.SELECTED[i]) for i in np.flatnonzero(cols < 0) if i != CHIN]
    if missing:
        raise SystemExit(f"PopSign file lacks points the model needs: {missing}")

    for c in ("offset", "length"):
        df[c] = pd.to_numeric(df[c]).astype(np.int64)
    if (df["offset"] + df["length"]).max() > len(raw):
        raise SystemExit("meta.csv points past the end of landmarks.npy (incomplete download?)")
    names = {s.lower(): s for s in labels}
    sign = df["sign"].str.lower().map(names)
    if sign.isna().any():
        raise SystemExit(f"PopSign signs that ISLR doesn't have: {sorted(df['sign'][sign.isna()].unique())[:10]}")
    split = df["split"].str.lower().map(lambda s: "val" if s.startswith("val") else s)
    if set(split) != {"train", "val", "test"}:
        raise SystemExit(f"unexpected PopSign splits: {sorted(set(split))}")
    out = pd.DataFrame({"sign": sign, "signer": "popsign:" + df["participant_id"], "split": split,
                        "src": df["offset"], "length": df["length"]})
    per_signer = out.groupby("signer")["split"].nunique()
    if (per_signer > 1).any():
        raise SystemExit(f"PopSign signers in more than one split: {list(per_signer[per_signer > 1].index)[:5]}")
    return out[out["length"] > 0].reset_index(drop=True), raw, cols


def to_59(block: np.ndarray, cols: np.ndarray, chin: np.ndarray) -> np.ndarray:
    """(T, 144, C) -> (T, 59, 2) float32 with the chin estimated; undetected points are NaN."""
    out = np.asarray(block[:, np.maximum(cols, 0), :2], dtype=np.float32)
    out[(out == 0).all(-1)] = np.nan  # some extractions write 0, 0 for "not detected"
    out[:, cols < 0] = np.nan
    if cols[CHIN] < 0:
        nose = out[:, NOSE_TIP]
        rel = (out[:, OTHER_FACE] - nose[:, None]).reshape(len(out), -1)
        out[:, CHIN] = nose + rel @ chin
    return out


def fit_chin(frames: np.ndarray, n: int = 20_000) -> tuple[np.ndarray, float]:
    """Linear chin position from the other face points, relative to the nose tip (so it works at any scale)."""
    f = np.asarray(frames[:: max(1, len(frames) // n)], dtype=np.float64)
    f = f[np.isfinite(f[:, FACE]).all((1, 2))]
    if len(f) < 50:
        raise SystemExit("too few ISLR frames with a face to estimate the chin")
    nose = f[:, NOSE_TIP]
    x, y = (f[:, OTHER_FACE] - nose[:, None]).reshape(len(f), -1), f[:, CHIN] - nose
    a, b = np.arange(len(f)) % 5 > 0, np.arange(len(f)) % 5 == 0  # fit on 80%, measure on 20%
    w = np.linalg.lstsq(x[a], y[a], rcond=1e-6)[0]
    err = np.linalg.norm(x[b] @ w - y[b], axis=1) / np.maximum(np.linalg.norm(y[b], axis=1), 1e-9)
    return w.astype(np.float32), float(np.median(err))


# ---------------------------------------------------------------- finding the same person
def signature(clip: np.ndarray) -> np.ndarray | None:
    """Movement of the main hand, independent of position, size and left/right; None if too short."""
    left, right = clip[:, lm.SEL_LEFT_HAND], clip[:, lm.SEL_RIGHT_HAND]
    ok_l, ok_r = np.isfinite(left).all((1, 2)), np.isfinite(right).all((1, 2))
    use_left = ok_l.sum() > ok_r.sum()
    h = left[ok_l] * np.array([-1, 1], np.float32) if use_left else right[ok_r]
    if len(h) < MIN_HAND_FRAMES:
        return None
    pos = np.linspace(0, len(h) - 1, SIG_STEPS)
    lo = pos.astype(int)
    hi, w = np.minimum(lo + 1, len(h) - 1), (pos - lo)[:, None, None]
    h = h[lo] * (1 - w) + h[hi] * w
    h = h - h.mean((0, 1))
    return (h / (np.sqrt((h**2).mean()) + 1e-9)).astype(np.float32).ravel()


def match_clips(sig_a: np.ndarray, sign_a: np.ndarray, sig_b: np.ndarray, sign_b: np.ndarray,
                threshold: float = SAME_CLIP) -> np.ndarray:
    """For each clip a: index of the same recording in b, or -1. Rows of NaN (no signature) never match."""
    match = np.full(len(sig_a), -1, np.int64)
    good_a, good_b = np.isfinite(sig_a[:, 0]), np.isfinite(sig_b[:, 0])
    for s in np.unique(sign_a):
        ia, ib = np.flatnonzero((sign_a == s) & good_a), np.flatnonzero((sign_b == s) & good_b)
        if len(ia) == 0 or len(ib) == 0:
            continue
        # Unit RMS, so mean squared distance = 2 - 2 * mean product.
        d2 = 2 - 2 * (sig_a[ia] @ sig_b[ib].T) / sig_a.shape[1]
        j = d2.argmin(1)
        hit = d2[np.arange(len(ia)), j] < threshold**2
        match[ia[hit]] = ib[j[hit]]
    return match


def link_signers(match: np.ndarray, signer_a: np.ndarray, signer_b: np.ndarray) -> dict[str, dict[str, int]]:
    """{ISLR signer: {PopSign signer: matching clips}} for pairs with at least MIN_LINKS matches."""
    hit = match >= 0
    pairs = Counter(zip(signer_a[hit], signer_b[match[hit]]))
    links: dict[str, dict[str, int]] = {}
    for (a, b), n in pairs.items():
        if n >= MIN_LINKS:
            links.setdefault(a, {})[b] = n
    return links


def assign_splits(islr: pd.DataFrame, pop: pd.DataFrame, islr_test: set[str], links: dict, match: np.ndarray
                  ) -> tuple[pd.Series, pd.Series, dict]:
    """Final split per clip ("" = left out), so that no person is in train and in a val/test set."""
    pop_split = pop.drop_duplicates("signer").set_index("signer")["split"].to_dict()
    blocked_pop = {p for s in islr_test for p in links.get(s, {}) if pop_split[p] == "train"}
    blocked_islr = {s for s, ps in links.items() if s not in islr_test
                    and any(pop_split[p] != "train" for p in ps)}
    new_pop = pop["split"].where(~pop["signer"].isin(blocked_pop), "")
    new_islr = pd.Series("train", index=islr.index)
    new_islr[match >= 0] = ""  # the PopSign copy of the same recording is used
    new_islr[islr["signer"].isin(blocked_islr)] = ""
    new_islr[islr["signer"].isin(islr_test)] = "test_islr"
    return new_islr, new_pop, {"popsign_signers_left_out": sorted(blocked_pop),
                               "islr_signers_left_out": sorted(blocked_islr)}


# ---------------------------------------------------------------- compatibility check
def body_shape(clips: list[np.ndarray]) -> dict[str, float]:
    """Typical proportions in shoulder widths. They must agree, or the coordinates mean different things."""
    p = 2 * lm.N_HAND  # nose, left shoulder, right shoulder, elbows, wrists
    rows = []
    for c in clips:
        n = normalize(c)
        with np.errstate(all="ignore"):
            hand = np.concatenate([n[:, lm.SEL_LEFT_HAND], n[:, lm.SEL_RIGHT_HAND]])
            size = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=-1)
        size = size[np.isfinite(size)]
        nose = n[:, p, 1][np.isfinite(n[:, p, 1])]
        eyes = n[:, FACE[7], 0] - n[:, FACE[6], 0]
        eyes = np.abs(eyes[np.isfinite(eyes)])
        rows.append([np.median(v) if len(v) else np.nan for v in (nose, size, eyes)])
    return dict(zip(["nose_height", "palm_length", "eye_distance"], np.nanmedian(np.array(rows), axis=0).tolist()))


def check_compatible(a: dict, b: dict, tolerance: float = 0.4) -> None:
    for k in a:
        ratio = b[k] / a[k] if a[k] else np.nan
        if not (1 - tolerance < ratio < 1 / (1 - tolerance)):
            raise SystemExit(f"PopSign and ISLR coordinates don't agree ({k}: ISLR {a[k]:.2f}, PopSign {b[k]:.2f} "
                             "shoulder widths). The PopSign file probably stores other units: don't mix them.")


# ---------------------------------------------------------------- main
def combine(islr_dir: str | Path, pop_dir: str | Path, out: str | Path, allow_no_links: bool = False,
            val_frac: float = 0.15, seed: int = 42) -> dict:
    islr_dir, pop_dir, out = Path(islr_dir), Path(pop_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / META_FILE).unlink(missing_ok=True)
    islr, labels = load_index(islr_dir)
    islr_frames = np.load(islr_dir / FRAMES_FILE, mmap_mode="r")
    islr_test = {f"islr:{s}" for s in signer_split(islr, val_frac, seed)[1]["signer"].unique()}  # as in the first run
    islr["signer"] = "islr:" + islr["signer"].astype(str)
    pop, raw, cols = read_popsign(pop_dir, labels)
    chin, chin_err = fit_chin(islr_frames)
    print(f"ISLR {len(islr)} clips, {islr['signer'].nunique()} signers | PopSign {len(pop)} clips, "
          f"{pop['signer'].nunique()} signers | chin estimate off by {chin_err:.1%} of the nose-chin distance")

    rng = np.random.default_rng(0)
    pick = lambda n: rng.choice(n, min(300, n), replace=False)  # noqa: E731
    get_islr = lambda i: np.asarray(islr_frames[islr["start"][i]: islr["start"][i] + islr["length"][i]])  # noqa: E731
    get_pop = lambda i: to_59(raw[pop["src"][i]: pop["src"][i] + pop["length"][i]], cols, chin)  # noqa: E731
    shape_a = body_shape([get_islr(i) for i in pick(len(islr))])
    shape_b = body_shape([get_pop(i) for i in pick(len(pop))])
    print("body proportions (shoulder widths): ISLR", {k: round(v, 2) for k, v in shape_a.items()},
          "| PopSign", {k: round(v, 2) for k, v in shape_b.items()})
    check_compatible(shape_a, shape_b)

    # One pass over both datasets: copy the frames and compute the signatures.
    pop["start"] = np.concatenate([[0], pop["length"].cumsum()[:-1]]).astype(np.int64)
    n_pop, total = int(pop["length"].sum()), int(pop["length"].sum()) + int(islr["length"].sum())
    islr["new"] = n_pop + np.concatenate([[0], islr["length"].cumsum()[:-1]]).astype(np.int64)
    tmp = out / (FRAMES_FILE + ".tmp")
    dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(total, lm.N_SELECTED, 2))
    sigs = []
    for df, get, start in ((pop, get_pop, "start"), (islr, get_islr, "new")):
        sig = np.full((len(df), SIG_STEPS * lm.N_HAND * 2), np.nan, np.float32)
        starts = df[start].to_numpy()
        for i in tqdm(range(len(df)), desc="PopSign" if df is pop else "ISLR"):
            clip = get(i)
            dst[starts[i]: starts[i] + len(clip)] = clip
            s = signature(clip)
            if s is not None:
                sig[i] = s
        sigs.append(sig)
    dst.flush()
    del dst
    tmp.replace(out / FRAMES_FILE)

    match = match_clips(sigs[1], islr["sign"].to_numpy(), sigs[0], pop["sign"].to_numpy())
    links = link_signers(match, islr["signer"].to_numpy(), pop["signer"].to_numpy())
    print(f"{int((match >= 0).sum())} ISLR clips are also in PopSign; same person found for "
          f"{len(links)}/{islr['signer'].nunique()} ISLR signers:")
    for s, ps in sorted(links.items()):
        print(f"  {s} = {ps}{'  (old test signer)' if s in islr_test else ''}")
    if not links and not allow_no_links:
        raise SystemExit("No person was found in both datasets. That is unexpected, and if the search failed, test "
                         "people could end up in training. Check before using --allow-no-links.")

    new_islr, new_pop, left_out = assign_splits(islr, pop, islr_test, links, match)
    index = pd.concat([
        pd.DataFrame({"sign": pop["sign"], "signer": pop["signer"], "start": pop["start"], "length": pop["length"],
                      "split": new_pop}),
        pd.DataFrame({"sign": islr["sign"], "signer": islr["signer"], "start": islr["new"], "length": islr["length"],
                      "split": new_islr}),
    ])
    index = index[index["split"] != ""].reset_index(drop=True)
    index.to_csv(out / "index.csv", index=False, encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    report = {
        "clips": index["split"].value_counts().to_dict(),
        "signers": index.groupby("split")["signer"].nunique().to_dict(),
        "clips_in_both": int((match >= 0).sum()), "links": links, **left_out,
        "unlinked_islr_test_signers": sorted(islr_test - set(links)),
        "chin_error": chin_err, "body_islr": shape_a, "body_popsign": shape_b,
    }
    (out / "combine_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / META_FILE).write_text(json.dumps({"format": FORMAT, "points": lm.SELECTED.tolist(), "coords": "xy",
                                             "n_clips": len(index), "n_frames": total}), encoding="utf-8")
    print("clips per split:", report["clips"], "| signers:", report["signers"])
    print("left out to keep test people unseen:", left_out)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--islr", required=True, type=Path, help="packed ISLR dataset")
    ap.add_argument("--popsign", required=True, type=Path, help="folder with landmarks.npy, meta.csv, selected_landmarks.json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--allow-no-links", action="store_true",
                    help="continue even if nobody was found in both datasets (test scores may then be too high)")
    a = ap.parse_args(argv)
    combine(a.islr, a.popsign, a.out, a.allow_no_links)


if __name__ == "__main__":
    main()
