"""Sequence classifiers over landmark features.

All models take ``x: (B, T, F)`` and ``mask: (B, T)`` (True = real frame) and
return logits ``(B, num_classes)``. ``model.embed(x, mask)`` returns the
pooled feature vector ("fingerprint") used by the personal correction memory.
"""

from __future__ import annotations

import torch.nn as nn

from letstalk.models.cnn_transformer import CNNTransformer
from letstalk.models.lstm import LSTMClassifier

MODELS = {
    "lstm": LSTMClassifier,
    "cnn_transformer": CNNTransformer,
}


def build_model(name: str, n_features: int, num_classes: int, **kwargs) -> nn.Module:
    try:
        cls = MODELS[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}") from None
    return cls(n_features=n_features, num_classes=num_classes, **kwargs)


__all__ = ["MODELS", "build_model", "CNNTransformer", "LSTMClassifier"]
