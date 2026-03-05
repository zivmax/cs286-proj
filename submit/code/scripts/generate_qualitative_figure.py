"""Generate qualitative comparison figures from multiple checkpoints.

This script reconstructs a full micrograph from tiled data, runs inference for
several checkpoints on the same sample, and saves a single subplot figure that
shows the input micrograph alongside model overlays. It follows the visualization
logic in ``src.inference.visualize_sample_prediction`` but keeps every model in a
shared figure instead of writing separate images.

Example
-------
uv run scripts/generate_qualitative_figure.py \
  --tile-manifest data/ds4_tiled/empiar_10028/manifest_eval.csv \
  --sample-idx 0 \
  --model cryolo=checkpoints/baselines/cryolo-ds4/best.pt|cryolo \
  --model topaz=checkpoints/baselines/topaz-ds4/best.pt|topaz \
  --model enhanced=checkpoints/ds4/enhanced-unet/best.pt|enhanced-unet \
  --output figures/qualitative.png

The model spec format is ``label=checkpoint_path|arch``; the ``|arch`` part is
optional and only needed when the checkpoint metadata does not contain
``model_name``.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple
import sys

# Ensure project root is on sys.path so `src` imports resolve when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

from src.data_loader import TiledCryoDataset
from src.evaluate import extract_peaks
from src.inference import _canvas_shape, _group_indices_by_micrograph, stitch_tiles
from src.models import get_model
from src.utils import get_autocast_device_type


@dataclass
class ModelSpec:
    label: str
    checkpoint: str
    arch: Optional[str] = None
    color: Optional[str] = None


COLORS = ["red", "orange", "cyan", "magenta", "yellow", "lime", "blue"]


def parse_model_specs(raw_specs: Sequence[str]) -> List[ModelSpec]:
    specs: List[ModelSpec] = []
    for idx, spec in enumerate(raw_specs):
        if "=" not in spec:
            raise ValueError(
                f"Invalid model spec '{spec}'. Expected format 'label=checkpoint|arch'"
            )
        label, rest = spec.split("=", 1)
        if "|" in rest:
            ckpt_path, arch = rest.split("|", 1)
            arch = arch.strip() or None
        else:
            ckpt_path, arch = rest, None
        specs.append(
            ModelSpec(label=label.strip(), checkpoint=ckpt_path.strip(), arch=arch)
        )
    # Assign distinct colors for overlay markers.
    for spec, color in zip(specs, COLORS):
        if spec.color is None:
            spec.color = color
    return specs


def reconstruct_micrograph(ds: TiledCryoDataset, tile_indices: Iterable[int]):
    metas: List[dict] = []
    for idx in tile_indices:
        _, _, meta = ds[idx]
        metas.append(meta)
    height, width = _canvas_shape(metas)

    img_accum = np.zeros((height, width), dtype=np.float32)
    img_weight = np.zeros((height, width), dtype=np.float32)
    gt_accum = np.zeros((height, width), dtype=np.float32)
    gt_weight = np.zeros((height, width), dtype=np.float32)

    for idx in tile_indices:
        x_tile, y_tile, meta = ds[idx]
        y0 = int(meta["y0"])
        x0 = int(meta["x0"])
        th = int(meta["height"])
        tw = int(meta["width"])

        x_np = x_tile.float().squeeze().cpu().numpy().astype(np.float32)
        y_np = y_tile.float().squeeze().cpu().numpy().astype(np.float32)

        stitch_tiles(img_accum, img_weight, x_np[:th, :tw], y0, x0)
        stitch_tiles(gt_accum, gt_weight, y_np[:th, :tw], y0, x0)

    img_full = np.divide(img_accum, np.maximum(img_weight, 1e-6))
    gt_full = np.divide(gt_accum, np.maximum(gt_weight, 1e-6))
    return img_full, gt_full


def run_model_on_tiles(
    ds: TiledCryoDataset,
    tile_indices: Sequence[int],
    spec: ModelSpec,
    device: torch.device,
    threshold: float,
    downsample: int,
    use_bf16: bool,
    default_model_name: str = "enhanced-unet",
) -> Tuple[np.ndarray, List[Tuple[float, float]], float]:
    ckpt = torch.load(spec.checkpoint, map_location=device)
    resolved = spec.arch or ckpt.get("model_name", default_model_name)
    model_cfg = dict(ckpt.get("model_cfg", {}))
    train_args = ckpt.get("train_args", {})

    model_cfg.setdefault("in_channels", 1)
    model_cfg.setdefault("out_channels", 1)

    baseline_names = {"cryolo", "cryo-yolo", "topaz", "cryo-topaz"}
    if resolved in baseline_names:
        if "model_width_mult" in train_args:
            try:
                model_cfg.setdefault(
                    "width_mult", float(train_args["model_width_mult"])
                )
            except Exception:
                pass
        if resolved in ("cryolo", "cryo-yolo"):
            try:
                base_from_ckpt = int(ckpt["model_state"]["stem.conv.weight"].shape[0])
                model_cfg.setdefault("base_channels", base_from_ckpt)
            except Exception:
                pass
    else:
        # Remove width_mult if present for U-Net models that do not accept it.
        model_cfg.pop("width_mult", None)

    model = get_model(resolved, **model_cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    autocast_dev = get_autocast_device_type(device)
    if use_bf16 and autocast_dev is not None:
        try:
            autocast_ctx = torch.amp.autocast(
                device_type=autocast_dev, dtype=torch.bfloat16
            )
        except Exception:
            autocast_ctx = nullcontext()
    else:
        autocast_ctx = nullcontext()

    # Infer canvas size once.
    metas = [ds[idx][2] for idx in tile_indices]
    height, width = _canvas_shape(metas)
    pred_accum = np.zeros((height, width), dtype=np.float32)
    pred_weight = np.zeros((height, width), dtype=np.float32)

    for idx in tile_indices:
        x_tile, _, meta = ds[idx]
        y0 = int(meta["y0"])
        x0 = int(meta["x0"])
        th = int(meta["height"])
        tw = int(meta["width"])

        x_in = x_tile.unsqueeze(0).to(device=device, dtype=torch.float32)
        with torch.no_grad(), autocast_ctx:
            pred_logits = model(x_in)
            pred = torch.sigmoid(pred_logits).squeeze().cpu()
            if pred.dtype in (torch.bfloat16, torch.float16):
                pred = pred.to(torch.float32)
            pred_np = pred.numpy()

        stitch_tiles(pred_accum, pred_weight, pred_np[:th, :tw], y0, x0)

    prob_map = np.divide(pred_accum, np.maximum(pred_weight, 1e-6))

    base_box = float(metas[0].get("box_size", 128.0))
    min_dist = max(1, int((base_box / max(1, downsample)) / 2))
    peaks = extract_peaks(prob_map, threshold=threshold, min_distance=min_dist)
    radius = float(base_box) / max(1, downsample) / 2.0
    return prob_map, peaks, radius


def save_base_image(img: np.ndarray, output_path: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img, cmap="gray", origin="lower", interpolation="nearest")
    ax.set_title("Denoised Micrograph")
    ax.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved base micrograph to {output_path}")


def save_overlay(
    img: np.ndarray,
    spec: ModelSpec,
    peaks: List[Tuple[float, float]],
    radius: float,
    output_path: Path,
    dpi: int,
):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img, cmap="gray", origin="lower", interpolation="nearest")
    ax.set_title(spec.label)
    ax.axis("off")
    for cx, cy in peaks:
        circ = patches.Circle(
            (cx, cy),
            radius=radius,
            linewidth=1.0,
            edgecolor=spec.color or "red",
            facecolor="none",
            alpha=0.9,
        )
        ax.add_patch(circ)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved overlay for {spec.label} to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate per-model qualitative figures (denoised + overlay)"
    )
    parser.add_argument("--tile-manifest", required=True, help="CSV manifest for tiled micrographs")
    parser.add_argument("--sample-idx", type=int, default=0, help="Dataset index to visualize")
    parser.add_argument("--model", action="append", required=True, help="Model spec 'label=checkpoint|arch' (arch optional)")
    parser.add_argument("--output-dir", type=str, default="figures/qualitative", help="Directory to write outputs (base + per-model overlays)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Peak threshold for particle picking")
    parser.add_argument("--downsample", type=int, default=1, help="Downsample factor used during preprocessing")
    parser.add_argument("--device", type=str, default="cpu", help="Device for inference (e.g., cpu, cuda, xpu)")
    parser.add_argument("--bf16", dest="bf16", action="store_true", help="Enable bfloat16 autocast where supported")
    parser.add_argument("--no-bf16", dest="bf16", action="store_false", help="Disable bfloat16 autocast")
    parser.set_defaults(bf16=False)
    parser.add_argument("--dpi", type=int, default=220, help="Figure DPI")
    args = parser.parse_args()

    specs = parse_model_specs(args.model)
    device = torch.device(args.device)

    ds = TiledCryoDataset(args.tile_manifest)
    if args.sample_idx < 0 or args.sample_idx >= len(ds):
        raise IndexError(
            f"sample_idx={args.sample_idx} out of range for dataset size {len(ds)}"
        )

    mg_map = _group_indices_by_micrograph(ds)
    target_row = ds.df.iloc[args.sample_idx]
    target_name = str(target_row["micrograph_name"])
    tile_indices = mg_map[target_name]

    img_full, _ = reconstruct_micrograph(ds, tile_indices)

    out_dir = Path(args.output_dir)
    save_base_image(img_full, output_path=out_dir / "denoised_micrograph.png", dpi=args.dpi)

    for spec in specs:
        prob_map, peaks, radius = run_model_on_tiles(
            ds=ds,
            tile_indices=tile_indices,
            spec=spec,
            device=device,
            threshold=args.threshold,
            downsample=args.downsample,
            use_bf16=args.bf16,
        )
        print(
            f"Model '{spec.label}': {len(peaks)} peaks detected at threshold {args.threshold}"
        )
        overlay_path = out_dir / f"{spec.label.replace(' ', '_')}_overlay.png"
        save_overlay(img_full, spec, peaks, radius, output_path=overlay_path, dpi=args.dpi)


if __name__ == "__main__":
    main()
