"""Evaluate a trained checkpoint on the signers it was not trained on.

    python -m letstalk.evaluate --model checkpoints/islr_cnn_transformer.pt --data data/islr

The held-out signers are rebuilt from the settings stored in the checkpoint
(``val_frac``, ``seed``, ``limit``), so they are exactly the people training
never saw. Writes to ``--out`` (default ``reports/<checkpoint name>/``):

    report.json      top-1/top-5, CPU latency, model size, fingerprint similarity
    per_sign.csv     accuracy for every sign, worst first
    confusions.csv   the most common mistakes (true sign -> predicted sign)
    confusion.npy    full confusion matrix (rows = true sign, columns = predicted)
    confusion.png    the matrix as a picture (if matplotlib is installed)

**Fingerprint similarity** describes how well corrections can be matched (the
correction memory, whose rule in ``letstalk.memory`` also uses the model's confidence). Cosine similarity is measured between pairs of held-out clips of the
same sign and of different signs. The suggested threshold lets only 1% of
different-sign pairs through, so a correction rarely overrides an unrelated
sign; the report also says what share of same-sign pairs still match.

Caveat: training picks its best epoch on these same signers, so accuracy here
is slightly optimistic. Say so in the report, or use a separate test split.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from letstalk.data import LandmarkDataset, load_index, signer_split
from letstalk.features import FeatureConfig
from letstalk.models import build_model
from letstalk.realtime.learning import is_close, is_right


def load_model(path: str | Path, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = FeatureConfig(**ckpt["feature_config"])
    labels = ckpt["labels"]
    model = build_model(ckpt["model_name"], cfg.n_features, len(labels), **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval().to(device), cfg, labels, ckpt


def held_out(data: Path, ckpt: dict, labels: dict[str, int], split: str | None = None) -> pd.DataFrame:
    """The validation signers of the training run that produced ``ckpt``, or the dataset's own ``split``."""
    args = ckpt.get("train_args") or {}
    df, data_labels = load_index(data)
    if data_labels != labels:
        raise SystemExit("the dataset's labels.json differs from the checkpoint's sign list")
    if split:
        if "split" not in df.columns:
            raise SystemExit("--split needs a dataset with a split column (letstalk.data.combine or prepare_bdslw60)")
        return df[df["split"] == split].reset_index(drop=True)
    limit, seed = args.get("limit"), args.get("seed", 42)
    if limit and limit < len(df):
        df = df.sample(n=limit, random_state=seed).reset_index(drop=True)
    _, val = signer_split(df, args.get("val_frac", 0.15), seed)
    return val


@torch.inference_mode()
def predict_all(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-5 predictions, true labels and unit-length fingerprints for every clip."""
    top5, ys, embs = [], [], []
    for x, m, y in loader:
        x, m = x.to(device), m.to(device)
        e = model.embed(x, m)
        logits = model.head(e) if hasattr(model, "head") else model(x, m)
        top5.append(logits.topk(min(5, logits.shape[1]), dim=1).indices.cpu().numpy())
        ys.append(y.numpy())
        embs.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
    return np.concatenate(top5), np.concatenate(ys), np.concatenate(embs)


def accuracy_tables(top5: np.ndarray, y: np.ndarray, classes: list[str]) -> tuple[dict, pd.DataFrame, pd.DataFrame, np.ndarray]:
    pred = top5[:, 0]
    n = len(classes)
    conf = np.zeros((n, n), np.int64)
    np.add.at(conf, (y, pred), 1)
    counts = conf.sum(1)
    in_top5 = (top5 == y[:, None]).any(1)
    per_sign = pd.DataFrame({
        "sign": classes,
        "clips": counts,
        "top1": np.divide(np.diag(conf), counts, out=np.full(n, np.nan), where=counts > 0),
        "top5": [in_top5[y == i].mean() if (y == i).any() else np.nan for i in range(n)],
    })
    per_sign["most_confused_with"] = [
        classes[int(np.argmax(np.where(np.arange(n) == i, -1, conf[i])))] if counts[i] and conf[i].sum() > conf[i, i]
        else "" for i in range(n)
    ]
    per_sign = per_sign.sort_values(["top1", "clips"], ascending=[True, False]).reset_index(drop=True)
    off = conf.copy()
    np.fill_diagonal(off, 0)
    ti, pi = np.nonzero(off)
    confusions = pd.DataFrame({
        "true": [classes[i] for i in ti], "predicted": [classes[j] for j in pi], "count": off[ti, pi],
        "share_of_true": off[ti, pi] / counts[ti],
    }).sort_values("count", ascending=False).reset_index(drop=True)
    seen = per_sign["clips"] > 0
    summary = {
        "clips": int(len(y)), "top1": float((pred == y).mean()) if len(y) else 0.0,
        "top5": float(in_top5.mean()) if len(y) else 0.0,
        "mean_per_sign_top1": float(per_sign.loc[seen, "top1"].mean()) if seen.any() else 0.0,
        "signs_below_50pct": int((per_sign.loc[seen, "top1"] < 0.5).sum()),
        "signs_evaluated": int(seen.sum()),
    }
    return summary, per_sign, confusions, conf


def similarity_stats(embs: np.ndarray, y: np.ndarray, max_clips: int = 2000, seed: int = 0) -> dict:
    """Cosine similarity of same-sign vs different-sign pairs, and a suggested memory threshold."""
    rng = np.random.default_rng(seed)
    if len(y) > max_clips:
        keep = rng.choice(len(y), max_clips, replace=False)
        embs, y = embs[keep], y[keep]
    sims = embs @ embs.T
    iu = np.triu_indices(len(y), k=1)
    s, same = sims[iu], (y[:, None] == y[None, :])[iu]
    if not same.any() or same.all():
        return {"pairs_same": int(same.sum()), "pairs_different": int((~same).sum()), "suggested_threshold": None}
    pct = (5, 25, 50, 75, 95, 99)
    thr = float(np.percentile(s[~same], 99))
    return {
        "clips_used": int(len(y)), "pairs_same": int(same.sum()), "pairs_different": int((~same).sum()),
        "same_sign": {f"p{p}": float(np.percentile(s[same], p)) for p in pct},
        "different_sign": {f"p{p}": float(np.percentile(s[~same], p)) for p in pct},
        "suggested_threshold": round(thr, 3),
        "same_sign_pairs_above_threshold": float((s[same] >= thr).mean()),
        "different_sign_pairs_above_0.9": float((s[~same] >= 0.9).mean()),
        "same_sign_pairs_above_0.9": float((s[same] >= 0.9).mean()),
    }


def practice_stats(top5: np.ndarray, y: np.ndarray, embs: np.ndarray, weights: np.ndarray) -> dict:
    """How learning mode would score these clips, as attempts at their own sign and at every other sign."""
    sims = embs @ (weights / np.linalg.norm(weights, axis=1, keepdims=True)).T
    rank = np.full(sims.shape, 5)  # 5 = not among the first five
    np.put_along_axis(rank, top5, np.arange(top5.shape[1])[None], axis=1)
    own = np.zeros(sims.shape, bool)
    own[np.arange(len(y)), y] = True
    right, close = is_right(rank, sims), is_close(rank, sims)
    return {f"{name}_{result}": float(v[which].mean()) if which.any() else None
            for name, which in (("correct_sign", own), ("other_sign", ~own))
            for result, v in (("right", right), ("close", close))}


@torch.inference_mode()
def cpu_latency(model, dataset, n: int = 50, threads: int = 4) -> dict:
    """Milliseconds per sign on the CPU, batch of 1 (as in the live app): features + model."""
    model = model.to("cpu").eval()
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        idx = [i % len(dataset) for i in range(n + 5)]
        feat_ms, model_ms = [], []
        for k, i in enumerate(idx):
            t0 = time.perf_counter()
            x, m, _ = dataset[i]
            t1 = time.perf_counter()
            model(x[None], m[None])
            t2 = time.perf_counter()
            if k >= 5:  # first calls are warm-up
                feat_ms.append((t1 - t0) * 1000)
                model_ms.append((t2 - t1) * 1000)
    finally:
        torch.set_num_threads(old)
    total = np.array(feat_ms) + np.array(model_ms)
    return {"threads": threads, "features_ms": float(np.median(feat_ms)), "model_ms": float(np.median(model_ms)),
            "total_ms_median": float(np.median(total)), "total_ms_p95": float(np.percentile(total, 95))}


def save_plot(conf: np.ndarray, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    rows = conf.sum(1, keepdims=True)
    norm = np.divide(conf, rows, out=np.zeros(conf.shape, float), where=rows > 0)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    ax.set(xlabel="predicted sign (index)", ylabel="true sign (index)", title="Confusion matrix, unseen signers")
    fig.colorbar(im, ax=ax, label="share of the true sign's clips")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def evaluate(model_path: str | Path, data: str | Path, out: str | Path | None = None, batch_size: int = 256,
             workers: int = 0, latency_clips: int = 50,
             split: str | None = None) -> dict:
    model_path, data = Path(model_path), Path(data)
    out = Path(out) if out else Path("reports") / (model_path.stem + (f"_{split}" if split else ""))
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, labels, ckpt = load_model(model_path, device)
    classes = [s for s, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    val = held_out(data, ckpt, labels, split)
    if len(val) == 0:
        raise SystemExit("no held-out clips: is this the dataset the model was trained on?")
    ds = LandmarkDataset(data, val, cfg)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=workers)

    t = time.time()
    top5, y, embs = predict_all(model, loader, device)
    summary, per_sign, confusions, conf = accuracy_tables(top5, y, classes)
    report = {
        "checkpoint": str(model_path), "data": str(data), "split": split or "val", "model": ckpt["model_name"],
        "signers_held_out": int(val["signer"].nunique()), **summary,
        "train_metrics": ckpt.get("metrics", {}), "train_args": ckpt.get("train_args", {}),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "file_mb": round(model_path.stat().st_size / 1e6, 2),
        "cpu_latency": cpu_latency(model, ds, latency_clips),
        "fingerprint_similarity": similarity_stats(embs, y),
        "learning_mode": practice_stats(top5, y, embs, model.head[-1].weight.detach().cpu().numpy()),
        "eval_seconds": round(time.time() - t, 1),
        "note": ("signers not used for training or for choosing the best epoch" if (split or "val") != "val"
                 else "best epoch was chosen on these signers, so accuracy is slightly optimistic"),
    }
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    per_sign.to_csv(out / "per_sign.csv", index=False, encoding="utf-8")
    confusions.head(200).to_csv(out / "confusions.csv", index=False, encoding="utf-8")
    np.save(out / "confusion.npy", conf)
    report["plot"] = save_plot(conf, out / "confusion.png")
    report["out"] = str(out)
    return report


def format_report(r: dict, per_sign: pd.DataFrame | None = None, confusions: pd.DataFrame | None = None) -> str:
    lat, sim = r["cpu_latency"], r["fingerprint_similarity"]
    lines = [
        f"{r['model']} on {r['clips']} clips from {r['signers_held_out']} unseen signers",
        f"top-1 {r['top1']:.1%}  top-5 {r['top5']:.1%}  mean per-sign top-1 {r['mean_per_sign_top1']:.1%}  "
        f"signs below 50%: {r['signs_below_50pct']}/{r['signs_evaluated']}",
        f"CPU ({lat['threads']} threads, batch 1): {lat['total_ms_median']:.1f} ms/sign median "
        f"(features {lat['features_ms']:.1f} + model {lat['model_ms']:.1f}), p95 {lat['total_ms_p95']:.1f}",
        f"size: {r['parameters'] / 1e6:.2f} M parameters, {r['file_mb']} MB file",
    ]
    if sim.get("suggested_threshold") is not None:
        lines.append(
            f"fingerprints: same-sign median {sim['same_sign']['p50']:.2f}, different-sign median "
            f"{sim['different_sign']['p50']:.2f}; suggested memory threshold {sim['suggested_threshold']} "
            f"(lets 1% of different-sign pairs through, keeps {sim['same_sign_pairs_above_threshold']:.0%} "
            f"of same-sign pairs; a threshold of 0.9 keeps {sim['same_sign_pairs_above_0.9']:.0%} and lets "
            f"{sim['different_sign_pairs_above_0.9']:.1%} of different-sign pairs through)")
    learn = r.get("learning_mode")
    if learn and learn["other_sign_right"] is not None:
        lines.append(f"learning mode: a correct sign scores right {learn['correct_sign_right']:.0%}, close "
                     f"{learn['correct_sign_close']:.0%}; another sign right {learn['other_sign_right']:.2%}, close "
                     f"{learn['other_sign_close']:.2%}")
    if per_sign is not None:
        worst = per_sign[per_sign["clips"] > 0].head(10)
        lines.append("hardest signs: " + ", ".join(f"{s} {a:.0%}" for s, a in zip(worst["sign"], worst["top1"])))
    if confusions is not None and len(confusions):
        lines.append("most common mistakes: " + ", ".join(
            f"{t}->{p} ({c})" for t, p, c in zip(confusions["true"][:8], confusions["predicted"][:8],
                                                 confusions["count"][:8])))
    lines.append(f"written to {r['out']}  ({r['note']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="checkpoint (.pt)")
    ap.add_argument("--data", required=True, type=Path, help="the dataset the model was trained on")
    ap.add_argument("--out", type=Path, default=None, help="report folder (default reports/<checkpoint name>)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--latency-clips", type=int, default=50)
    ap.add_argument("--split", default=None, choices=["val", "test", "test_islr"],
                    help="for a combined dataset: which held-out people to score (see letstalk.data.combine)")
    args = ap.parse_args(argv)
    r = evaluate(args.model, args.data, args.out, args.batch_size, args.workers, args.latency_clips, args.split)
    out = Path(r["out"])
    print(format_report(r, pd.read_csv(out / "per_sign.csv"), pd.read_csv(out / "confusions.csv")))


if __name__ == "__main__":
    main()
