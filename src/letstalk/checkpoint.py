"""Save/load a trained model together with everything needed to run it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from letstalk.features import FeatureConfig, preprocess
from letstalk.models import build_model


def save_checkpoint(path: str | Path, model, model_name: str, model_kwargs: dict, cfg: FeatureConfig,
                    labels: dict[str, int], metrics: dict | None = None, extra: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "model_kwargs": model_kwargs,
            "feature_config": cfg.to_dict(),
            "labels": labels,
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
            **(extra or {}),
        },
        path,
    )


class Predictor:
    """Loads a checkpoint and classifies raw ``(T, 543, 3)`` landmark sequences."""

    def __init__(self, path: str | Path, device: str = "cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        self.cfg = FeatureConfig(**ckpt["feature_config"])
        self.labels = ckpt["labels"]
        self.classes = [s for s, _ in sorted(self.labels.items(), key=lambda kv: kv[1])]
        self.model = build_model(ckpt["model_name"], self.cfg.n_features, len(self.classes), **ckpt["model_kwargs"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(device)
        self.device = device
        self.metrics = ckpt.get("metrics", {})
        self.train_args = ckpt.get("train_args", {})

    @torch.inference_mode()
    def embed(self, frames: np.ndarray) -> np.ndarray:
        """Unit-length fingerprint of a raw ``(T, 543, 3)`` sign clip."""
        x, mask = preprocess(frames, self.cfg)
        x = torch.from_numpy(x)[None].to(self.device)
        m = torch.from_numpy(mask)[None].to(self.device)
        e = self.model.embed(x, m)[0]
        return torch.nn.functional.normalize(e, dim=0).cpu().numpy()

    @torch.inference_mode()
    def predict_proba(self, frames: np.ndarray) -> np.ndarray:
        x, mask = preprocess(frames, self.cfg)
        x = torch.from_numpy(x)[None].to(self.device)
        m = torch.from_numpy(mask)[None].to(self.device)
        return torch.softmax(self.model(x, m), dim=-1)[0].cpu().numpy()

    def predict(self, frames: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        p = self.predict_proba(frames)
        idx = np.argsort(p)[::-1][:top_k]
        return [(self.classes[i], float(p[i])) for i in idx]
