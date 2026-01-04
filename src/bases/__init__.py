"""Baseline model registry (Topaz, crYOLO, CryoTransformer).

These models are intentionally lightweight approximations of the original
architectures so they can be fine-tuned on CryoCRAB within this codebase
without external dependencies.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable

from .topaz import TopazNet
from .cryolo import CryoloNet
from .cryotransformer import CryoTransformer

BaselineFactory = Callable[..., object]

BASELINE_REGISTRY: Dict[str, BaselineFactory] = {
    "topaz": TopazNet,
    "cryo-topaz": TopazNet,
    "cryolo": CryoloNet,
    "cryo-yolo": CryoloNet,
    "cryotransformer": CryoTransformer,
    "cryo-transformer": CryoTransformer,
}


def available_baselines() -> Iterable[str]:
    return sorted({"topaz", "cryolo", "cryotransformer"})


def get_baseline_model(name: str, **kwargs):
    key = name.lower().strip()
    if key not in BASELINE_REGISTRY:
        raise ValueError(
            f"Unknown baseline '{name}'. Available: {', '.join(available_baselines())}"
        )
    return BASELINE_REGISTRY[key](**kwargs)


__all__ = [
    "get_baseline_model",
    "available_baselines",
    "TopazNet",
    "CryoloNet",
    "CryoTransformer",
    "BASELINE_REGISTRY",
]
