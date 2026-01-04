"""Model registry for easy model selection across training, eval, and inference."""

from __future__ import annotations

from typing import Callable, Dict, Iterable

from .unet_enhanced import EnhancedUNet
from .unet_vanilla import VanillaUNet
from ..bases import TopazNet, CryoloNet, CryoTransformer

ModelFn = Callable[..., object]


MODEL_REGISTRY: Dict[str, ModelFn] = {
    "enhanced-unet": EnhancedUNet,
    "enhanced": EnhancedUNet,
    "unet-enhanced": EnhancedUNet,
    "vanilla-unet": VanillaUNet,
    "vanilla": VanillaUNet,
    "unet-vanilla": VanillaUNet,
    "topaz": TopazNet,
    "cryo-topaz": TopazNet,
    "cryolo": CryoloNet,
    "cryo-yolo": CryoloNet,
    "cryotransformer": CryoTransformer,
    "cryo-transformer": CryoTransformer,
}


def available_models() -> Iterable[str]:
    """Return canonical model names users can pass in CLI flags."""
    return sorted(
        {
            "enhanced-unet",
            "vanilla-unet",
            "topaz",
            "cryolo",
            "cryotransformer",
        }
    )


def get_model(name: str, **kwargs):
    """Instantiate a model by registry key."""
    key = name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {', '.join(available_models())}"
        )
    return MODEL_REGISTRY[key](**kwargs)


__all__ = [
    "get_model",
    "available_models",
    "MODEL_REGISTRY",
    "EnhancedUNet",
    "VanillaUNet",
    "TopazNet",
    "CryoloNet",
    "CryoTransformer",
]
