"""Baseline model registry (Topaz, crYOLO).

These models are intentionally lightweight approximations of the original
architectures so they can be fine-tuned on CryoCRAB within this codebase
without external dependencies.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable

from .topaz import TopazNet
from .cryolo import CryoloNet

BaselineFactory = Callable[..., object]

BASELINE_REGISTRY: Dict[str, BaselineFactory] = {
    "topaz": TopazNet,
    "cryo-topaz": TopazNet,
    "cryolo": CryoloNet,
    "cryo-yolo": CryoloNet,
}


def available_baselines() -> Iterable[str]:
    return sorted({"topaz", "cryolo"})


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
    "BASELINE_REGISTRY",
]
