"""Train a sign classifier on a prepared dataset.

    python -m letstalk.train --data data/islr --model cnn_transformer --epochs 60
    python -m letstalk.train --data data/islr --model lstm --epochs 60

    # Quick bug check on a random 2,000 clips:
    python -m letstalk.train --data data/islr --limit 2000 --epochs 3

    # Continue after an interruption (e.g. a Colab disconnect), same arguments plus --resume:
    python -m letstalk.train --data data/islr --model cnn_transformer --epochs 60 --resume

    # Bangla, starting from the ASL model (transfer learning):
    python -m letstalk.train --data data/bdslw401 --init checkpoints/islr_cnn_transformer.pt

Validation holds out whole signers, so the reported accuracy is for people the
model has never seen. The best checkpoint is written to --out.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from letstalk.checkpoint import save_checkpoint
from letstalk.data import LandmarkDataset, load_index, signer_split
from letstalk.features import FeatureConfig
from letstalk.models import build_model


def evaluate(model, loader, device) -> dict:
    model.eval()
    correct1 = correct5 = n = 0
    with torch.inference_mode():
        for x, m, y in loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            logits = model(x, m)
            top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices
            correct1 += (top5[:, 0] == y).sum().item()
            correct5 += (top5 == y[:, None]).any(1).sum().item()
            n += len(y)
    return {"top1": correct1 / max(n, 1), "top5": correct5 / max(n, 1)}


def load_init(model: nn.Module, path: str) -> None:
    """Load weights from another checkpoint, skipping the classifier head if sizes differ."""
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    own = model.state_dict()
    kept = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(kept, strict=False)
    print(f"init: loaded {len(kept)}/{len(own)} tensors from {path}")


def last_path(out: Path) -> Path:
    """Where the resumable training state for checkpoint ``out`` is kept."""
    return out.with_suffix(".last.pt")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--model", default="cnn_transformer", choices=["cnn_transformer", "lstm"])
    ap.add_argument("--out", type=Path, default=None, help="checkpoint path (default checkpoints/<data>_<model>.pt)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--keep-handless", action="store_true",
                    help="keep frames where no hand was detected (arms and face are still visible)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--init", default=None, help="checkpoint to start from (transfer learning)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="train on a random N clips only (quick bug check)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>.last.pt if it exists")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop cleanly before this much time is used (e.g. a Kaggle/Colab session limit); "
                         "continue later with --resume")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out or Path("checkpoints") / f"{args.data.name}_{args.model}.pt"

    df, labels = load_index(args.data)
    if args.limit and args.limit < len(df):
        df = df.sample(n=args.limit, random_state=args.seed).reset_index(drop=True)
    train_df, val_df = signer_split(df, args.val_frac, args.seed)
    cfg = FeatureConfig(seq_len=args.seq_len, drop_handless_frames=not args.keep_handless)
    print(f"{len(labels)} signs | train {len(train_df)} | val {len(val_df)} | device {device}")

    train_dl = DataLoader(
        LandmarkDataset(args.data, train_df, cfg, train=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=len(train_df) > args.batch_size,
        persistent_workers=args.workers > 0,
    )
    val_dl = DataLoader(
        LandmarkDataset(args.data, val_df, cfg), batch_size=args.batch_size, num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )

    model_kwargs: dict = {}
    model = build_model(args.model, cfg.n_features, len(labels), **model_kwargs).to(device)
    if args.init:
        load_init(model, args.init)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {args.model}: {n_params / 1e6:.2f}M parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * max(1, len(train_dl))
    # 10% warm-up; at least 2.5 steps so very short runs don't hit a zero-length warm-up in OneCycleLR.
    pct_start = min(0.3, max(0.1, 2.5 / steps))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=pct_start)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # Arguments that must not change between a run and its --resume. Paths are compared by
    # name only, so a run can continue on another machine (e.g. a new Kaggle session).
    run_args = {k: v for k, v in vars(args).items()
                if k in ("model", "epochs", "batch_size", "lr", "weight_decay", "label_smoothing",
                         "seq_len", "val_frac", "seed", "limit", "keep_handless")}
    run_args["data"] = Path(args.data).name
    run_args["init"] = Path(args.init).name if args.init else None
    last = last_path(out)
    best, history, start = -1.0, [], 1
    if args.resume and last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        saved = {"keep_handless": False, **state["args"]}  # runs saved before the option existed
        changed = {k: (saved.get(k), v) for k, v in run_args.items() if saved.get(k) != v}
        if changed:
            raise SystemExit(f"--resume: these arguments differ from the saved run (saved, now): {changed}. "
                             f"Use the saved values, or delete {last} to start over.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        best, history, start = state["best"], state["history"], state["epoch"] + 1
        torch.set_rng_state(state["torch_rng"].cpu())
        print(f"resumed after epoch {state['epoch']} (best val top1 {best:.3f})")
    elif args.resume:
        print(f"--resume: no {last}, starting from scratch")

    t_start, longest_epoch, finished = time.time(), 0.0, True
    for epoch in range(start, args.epochs + 1):
        if args.max_minutes is not None and epoch > start:
            # Stop if one more epoch (plus 10% margin) would not fit in the budget.
            if time.time() - t_start + 1.1 * longest_epoch > args.max_minutes * 60:
                print(f"time budget of {args.max_minutes:g} min reached after epoch {epoch - 1}: "
                      f"run the same command with --resume to continue", flush=True)
                finished = False
                break
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, m, y in train_dl:
            x, m, y = x.to(device), m.to(device), y.to(device)
            loss = loss_fn(model(x, m), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(y)
            n += len(y)
        metrics = evaluate(model, val_dl, device) if len(val_df) else {"top1": 0.0, "top5": 0.0}
        metrics.update(epoch=epoch, loss=total / max(n, 1))
        history.append(metrics)
        flag = ""
        if metrics["top1"] > best:
            best = metrics["top1"]
            save_checkpoint(out, model, args.model, model_kwargs, cfg, labels, metrics, extra={"train_args": run_args})
            flag = "  * saved"
        print(f"epoch {epoch:3d} loss {metrics['loss']:.3f} val top1 {metrics['top1']:.3f} "
              f"top5 {metrics['top5']:.3f} ({time.time() - t0:.0f}s){flag}", flush=True)
        tmp = last.with_name(last.name + ".tmp")
        torch.save({"args": run_args, "epoch": epoch, "best": best, "history": history,
                    "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "torch_rng": torch.get_rng_state()}, tmp)
        tmp.replace(last)  # never leave a half-written state file
        longest_epoch = max(longest_epoch, time.time() - t0)

    out.with_suffix(".history.json").write_text(json.dumps(history, indent=1))
    done = len(history) and history[-1]["epoch"]
    status = "finished" if finished else f"paused at epoch {done}/{args.epochs}"
    print(f"{status}: best val top1 {best:.3f} -> {out}")


if __name__ == "__main__":
    main()
