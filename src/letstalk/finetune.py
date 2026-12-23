"""Retrain the model on one user's corrections, mixed with the original data.

    python -m letstalk.finetune --user sudha --model checkpoints/islr_cnn_transformer.pt --data data/islr

Corrections (made in the app with ``--user``) already work through the correction
memory. This makes them permanent in a personal model,
``checkpoints/<model>_<user>.pt``; the shared model is never changed.

* The original training clips are mixed in, so the model doesn't forget other signs.
* Words the model doesn't know yet get a new output.
* Accuracy is reported before and after on people the model never trained on, and
  on corrections kept out of training (the newest clip of every word corrected at
  least 3 times). If accuracy on other people drops by more than ``--max-drop``,
  nothing is saved.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from letstalk.checkpoint import save_checkpoint
from letstalk.data import LandmarkDataset, load_index, signer_split
from letstalk.features import FeatureConfig
from letstalk.models import build_model
from letstalk.train import evaluate


def load_corrections(root: Path) -> pd.DataFrame:
    path = root / "corrections.csv"
    if not path.exists():
        raise SystemExit(f"no corrections in {root}. Run the app with --user and correct some signs first.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.empty:
        raise SystemExit(f"{path} is empty: correct some signs first")
    return df


def hold_out_newest(df: pd.DataFrame, min_clips: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the newest clip of every word with at least ``min_clips`` corrections for testing."""
    big = df.groupby("label")["path"].transform("size") >= min_clips
    test = big & ~df.duplicated("label", keep="last")
    return df[~test].reset_index(drop=True), df[test].reset_index(drop=True)


def grow_classifier(old: dict, model: nn.Module) -> None:
    """Load weights from a model with fewer signs. Outputs of the new signs keep their fresh start."""
    state = model.state_dict()
    for name, value in old.items():
        if state[name].shape == value.shape:
            state[name] = value
        else:  # the classifier's weight and bias: one row per sign
            state[name][: len(value)] = value
    model.load_state_dict(state)


def finetune(model_path: Path, data: Path, user_dir: Path, out: Path, epochs: int = 3, lr: float = 1e-4,
             replay: int = 2000, share: float = 0.2, val_clips: int = 3000, batch_size: int = 64,
             max_drop: float = 0.02, workers: int = 0, seed: int = 42) -> dict:
    if out.resolve() == model_path.resolve():
        raise SystemExit("--out must differ from --model: the shared model is never overwritten")
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg, old_labels = FeatureConfig(**ckpt["feature_config"]), ckpt["labels"]

    df, data_labels = load_index(data)
    if data_labels != old_labels:
        raise SystemExit(f"{data} is not the dataset {model_path.name} was trained on (different signs)")
    args = ckpt.get("train_args") or {}
    train_df, val_df = signer_split(df, args.get("val_frac", 0.15), args.get("seed", seed))
    train_df = train_df.sample(n=min(replay, len(train_df)), random_state=seed)
    val_df = val_df.sample(n=min(val_clips, len(val_df)), random_state=seed)

    corrections = load_corrections(user_dir)
    labels = dict(old_labels)
    for word in corrections["label"]:
        labels.setdefault(word, len(labels))
    corrections["label_name"], corrections["label"] = corrections["label"], corrections["label"].map(labels)
    mine, mine_test = hold_out_newest(corrections)
    new_words = [w for w in labels if w not in old_labels]
    print(f"{len(corrections)} corrections of {corrections['label'].nunique()} words ({len(new_words)} new), "
          f"{len(mine_test)} kept for testing | {len(train_df)} original clips mixed in")

    def loader(root, frame):
        return DataLoader(LandmarkDataset(root, frame, cfg), batch_size=256, num_workers=workers)

    def scores(model) -> dict:
        return {"others": evaluate(model, loader(data, val_df), device)["top1"] if len(val_df) else None,
                "corrections_test": evaluate(model, loader(user_dir, mine_test), device)["top1"] if len(mine_test) else None,
                "corrections_train": evaluate(model, loader(user_dir, mine), device)["top1"]}

    model = build_model(ckpt["model_name"], cfg.n_features, len(labels), **ckpt["model_kwargs"])
    grow_classifier(ckpt["state_dict"], model)
    model.to(device)
    before = scores(model)

    # Corrections make up `share` of every batch on average, however few there are.
    train_set = ConcatDataset([LandmarkDataset(data, train_df, cfg, train=True),
                               LandmarkDataset(user_dir, mine, cfg, train=True)])
    weights = np.r_[np.full(len(train_df), (1 - share) / len(train_df)), np.full(len(mine), share / len(mine))]
    n = max(batch_size, round(len(train_df) / (1 - share)))
    sampler = WeightedRandomSampler(torch.from_numpy(weights), n, generator=torch.Generator().manual_seed(seed))
    train_dl = DataLoader(train_set, batch_size=batch_size, sampler=sampler, num_workers=workers, drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for epoch in range(1, epochs + 1):
        model.train()
        for m in model.modules():  # keep the original data's statistics
            if isinstance(m, nn.BatchNorm1d):
                m.eval()
        total = 0.0
        for x, mask, y in train_dl:
            loss = loss_fn(model(x.to(device), mask.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        print(f"epoch {epoch}/{epochs} loss {total / len(train_dl):.3f}", flush=True)
    after = scores(model)

    def pct(v):
        return "not measured" if v is None else f"{v:.1%}"

    for key, text in [("others", "people never trained on"), ("corrections_test", "your corrections kept for testing"),
                      ("corrections_train", "your corrections used in training")]:
        print(f"{text:36s} {pct(before[key]):>12s} -> {pct(after[key])}")
    drop = (before["others"] - after["others"]) if before["others"] is not None else 0.0
    saved = drop <= max_drop
    if saved:
        extra = {"train_args": args, "finetuned_from": model_path.name, "new_words": new_words}
        save_checkpoint(out, model.cpu(), ckpt["model_name"], ckpt["model_kwargs"], cfg, labels,
                        {**ckpt.get("metrics", {}), "finetune_before": before, "finetune_after": after}, extra=extra)
        print(f"saved {out}")
    else:
        print(f"NOT SAVED: accuracy on other people fell by {drop:.1%} (limit {max_drop:.1%}). "
              "Try fewer --epochs, a lower --lr or a smaller --share.")
    return {"before": before, "after": after, "saved": saved, "new_words": new_words}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path, help="the dataset the model was trained on")
    ap.add_argument("--user-data", type=Path, default=Path("user_data"))
    ap.add_argument("--out", type=Path, default=None, help="default: <model>_<user>.pt next to the model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--replay", type=int, default=2000, help="original clips mixed in")
    ap.add_argument("--share", type=float, default=0.2, help="part of each batch that is corrections")
    ap.add_argument("--max-drop", type=float, default=0.02, help="largest accepted accuracy loss on other people")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    from letstalk.app import language

    lang = language(list(torch.load(a.model, map_location="cpu", weights_only=False)["labels"]))
    out = a.out or a.model.with_name(f"{a.model.stem}_{a.user}.pt")
    finetune(a.model, a.data, a.user_data / a.user / lang, out, a.epochs, a.lr, a.replay, a.share,
             max_drop=a.max_drop, workers=a.workers)


if __name__ == "__main__":
    main()
