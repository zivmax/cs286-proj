"""Generate per-EMPIAR qualitative figures for the best model.

This script iterates over EMPIAR manifests, reconstructs a full micrograph
(from tiles), runs a single model checkpoint, and writes one figure per
EMPIAR ID. Each figure contains two subplots: the denoised micrograph and
the model's prediction overlay (circle markers on the micrograph).

Example
-------
uv run scripts/generate_best_model_empiar_overlays.py \
  --checkpoint checkpoints/ds4/enhanced-unet/best.pt \
  --arch enhanced-unet \
  --output-dir figures/qualitative/best_model \
  --tile-root data/ds4_tiled \
  --empiar-ids 10028 10078 10153 10185 10216 10576 10723 11068 11075 11080 \
  --sample-idx 0 \
  --threshold 0.5 \
  --downsample 1
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

# Ensure project root is on sys.path so `src` imports resolve when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import TiledCryoDataset
from src.evaluate import extract_peaks
from src.inference import _canvas_shape, _group_indices_by_micrograph, stitch_tiles
from src.models import get_model
from src.utils import get_autocast_device_type


@dataclass
class ModelConfig:
    checkpoint: str
    arch: str
    color: str = "red"


def reconstruct_micrograph(ds: TiledCryoDataset, tile_indices: Iterable[int]):
    metas: List[dict] = []
    for idx in tile_indices:
        _, _, meta = ds[idx]
        metas.append(meta)
    height, width = _canvas_shape(metas)

    img_accum = np.zeros((height, width), dtype=np.float32)
    img_weight = np.zeros((height, width), dtype=np.float32)

    for idx in tile_indices:
        x_tile, _, meta = ds[idx]
        y0 = int(meta["y0"])
        x0 = int(meta["x0"])
        th = int(meta["height"])
        tw = int(meta["width"])

        x_np = x_tile.float().squeeze().cpu().numpy().astype(np.float32)
        stitch_tiles(img_accum, img_weight, x_np[:th, :tw], y0, x0)

    img_full = np.divide(img_accum, np.maximum(img_weight, 1e-6))
    return img_full


def run_model_on_tiles(
    ds: TiledCryoDataset,
    tile_indices: Sequence[int],
    model_cfg: ModelConfig,
    device: torch.device,
    threshold: float,
    downsample: int,
    use_bf16: bool,
    default_model_name: str = "enhanced-unet",
) -> Tuple[np.ndarray, List[Tuple[float, float]], float]:
    ckpt = torch.load(model_cfg.checkpoint, map_location=device)
    resolved = model_cfg.arch or ckpt.get("model_name", default_model_name)
    cfg = dict(ckpt.get("model_cfg", {}))
    train_args = ckpt.get("train_args", {})

    cfg.setdefault("in_channels", 1)
    cfg.setdefault("out_channels", 1)

    baseline_names = {"cryolo", "cryo-yolo", "topaz", "cryo-topaz"}
    if resolved in baseline_names:
        if "model_width_mult" in train_args:
            try:
                cfg.setdefault("width_mult", float(train_args["model_width_mult"]))
            except Exception:
                pass
        if resolved in ("cryolo", "cryo-yolo"):
            try:
                base_from_ckpt = int(ckpt["model_state"]["stem.conv.weight"].shape[0])
                cfg.setdefault("base_channels", base_from_ckpt)
            except Exception:
                pass
    else:
        cfg.pop("width_mult", None)

    model = get_model(resolved, **cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    autocast_dev = get_autocast_device_type(device)
    if use_bf16 and autocast_dev is not None:
        try:
            autocast_ctx = torch.amp.autocast(device_type=autocast_dev, dtype=torch.bfloat16)
        except Exception:
            autocast_ctx = nullcontext()
    else:
        autocast_ctx = nullcontext()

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


def save_side_by_side(
    img: np.ndarray,
    peaks: List[Tuple[float, float]],
    radius: float,
    label: str,
    color: str,
    output_path: Path,
    dpi: int,
):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(img, cmap="gray", origin="lower", interpolation="nearest")
    axes[0].set_title("Denoised Micrograph")
    axes[0].axis("off")

    axes[1].imshow(img, cmap="gray", origin="lower", interpolation="nearest")
    axes[1].set_title("Prediction Overlay")
    axes[1].axis("off")

    for cx, cy in peaks:
        circ = patches.Circle(
            (cx, cy),
            radius=radius,
            linewidth=.7,
            edgecolor=color,
            facecolor="none",
            alpha=0.9,
        )
        axes[1].add_patch(circ)

    fig.suptitle(label)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved {output_path}")


def select_tile_indices(ds: TiledCryoDataset, sample_idx: int):
    if sample_idx < 0 or sample_idx >= len(ds):
        raise IndexError(f"sample_idx={sample_idx} out of range for dataset size {len(ds)}")
    mg_map = _group_indices_by_micrograph(ds)
    target_row = ds.df.iloc[sample_idx]
    target_name = str(target_row["micrograph_name"])
    tile_indices = mg_map[target_name]
    return tile_indices, target_name


def parse_args():
    parser = argparse.ArgumentParser(description="Generate side-by-side qualitative figures for EMPIAR manifests")
    parser.add_argument(
        "--empiar-ids",
        nargs="+",
        default=["10028", "10078", "10153", "10185", "10216", "10576", "10723", "11068", "11075", "11080"],
        help="List of EMPIAR IDs to process",
    )
    parser.add_argument("--tile-root", type=str, default="data/ds4_tiled", help="Root directory containing EMPIAR folders")
    parser.add_argument("--manifest-name", type=str, default="manifest_eval.csv", help="Manifest filename inside each EMPIAR folder")
    parser.add_argument("--sample-idx", type=int, default=0, help="Dataset index to visualize from each manifest")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--arch", type=str, default="enhanced-unet", help="Model architecture name")
    parser.add_argument("--threshold", type=float, default=0.5, help="Peak threshold for particle picking")
    parser.add_argument("--downsample", type=int, default=1, help="Downsample factor used during preprocessing")
    parser.add_argument("--output-dir", type=str, default="figures/qualitative/best_model", help="Directory to write output figures")
    parser.add_argument("--device", type=str, default="cpu", help="Device for inference (e.g., cpu, cuda, xpu)")
    parser.add_argument("--bf16", dest="bf16", action="store_true", help="Enable bfloat16 autocast where supported")
    parser.add_argument("--no-bf16", dest="bf16", action="store_false", help="Disable bfloat16 autocast")
    parser.set_defaults(bf16=False)
    parser.add_argument("--dpi", type=int, default=220, help="Figure DPI")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    model_cfg = ModelConfig(checkpoint=args.checkpoint, arch=args.arch)

    output_dir = Path(args.output_dir)
    tile_root = Path(args.tile_root)

    for empiar_id in args.empiar_ids:
        folder = tile_root / f"empiar_{empiar_id}"
        manifest_path = folder / args.manifest_name
        if not manifest_path.exists():
            print(f"Skipping EMPIAR {empiar_id}: missing {manifest_path}")
            continue

        ds = TiledCryoDataset(str(manifest_path))
        try:
            tile_indices, micrograph_name = select_tile_indices(ds, args.sample_idx)
        except Exception as exc:
            print(f"Skipping EMPIAR {empiar_id}: {exc}")
            continue

        img_full = reconstruct_micrograph(ds, tile_indices)
        _, peaks, radius = run_model_on_tiles(
            ds=ds,
            tile_indices=tile_indices,
            model_cfg=model_cfg,
            device=device,
            threshold=args.threshold,
            downsample=args.downsample,
            use_bf16=args.bf16,
        )

        label = f"EMPIAR-{empiar_id} | {micrograph_name}"
        out_path = output_dir / f"empiar_{empiar_id}_idx{args.sample_idx}.png"
        save_side_by_side(
            img=img_full,
            peaks=peaks,
            radius=radius,
            label=label,
            color=model_cfg.color,
            output_path=out_path,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()
