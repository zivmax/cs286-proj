"""
Inference script for Cryo-EM particle picking.

- Load preprocessed micrographs
- Tile into overlapping 1024x1024 patches (configurable overlap)
- Run U-Net inference
- Stitch probability maps with overlap-aware weighting
- Extract particle coordinates at native resolution
- Write STAR file
"""

import os
import argparse
from typing import List, Tuple
import numpy as np
import torch
from tqdm import tqdm
from contextlib import nullcontext
import matplotlib.pyplot as plt
import starfile
import pandas as pd

from .utils import load_mrc, find_mrc_list, read_boxsize_csv, generate_tiles
from .preprocess import preprocess_image_for_tile
from .data_loader import TiledCryoDataset
from .evaluate import extract_peaks
from .models import get_model, available_models
from .models.unet_enhanced import AttentionGate


def _get_window(h: int, w: int, sigma: float = 0.5) -> np.ndarray:
    """Generate a separable 2D Gaussian window for smooth blending."""

    y = np.linspace(-1, 1, h)
    x = np.linspace(-1, 1, w)
    gauss_y = np.exp(-(y**2) / (2 * sigma**2))
    gauss_x = np.exp(-(x**2) / (2 * sigma**2))
    return np.outer(gauss_y, gauss_x)


def stitch_tiles(accum, weight, patch, y, x):
    """Blend tiles with a Gaussian window to avoid seam artifacts."""

    h, w = patch.shape
    window = _get_window(h, w)
    accum[y : y + h, x : x + w] += patch * window
    weight[y : y + h, x : x + w] += window


def _group_indices_by_micrograph(ds: TiledCryoDataset) -> dict[str, list[int]]:
    """Map micrograph_name -> list of dataset indices."""

    mg_to_indices: dict[str, list[int]] = {}
    for pos, _ in enumerate(ds.items):
        row = ds.df.iloc[pos]
        name = str(row["micrograph_name"])
        mg_to_indices.setdefault(name, []).append(pos)
    return mg_to_indices


def _canvas_shape(meta_list: List[dict]) -> tuple[int, int]:
    """Infer full micrograph canvas size from tile metadata."""

    if not meta_list:
        raise ValueError("No tiles provided to infer canvas shape")

    h = max(int(m.get("micrograph_height", 0)) for m in meta_list)
    w = max(int(m.get("micrograph_width", 0)) for m in meta_list)

    if h > 0 and w > 0:
        return h, w

    max_h = 0
    max_w = 0
    for m in meta_list:
        y0 = int(m["y0"])
        x0 = int(m["x0"])
        th = int(m["height"])
        tw = int(m["width"])
        max_h = max(max_h, y0 + th)
        max_w = max(max_w, x0 + tw)
    return max_h, max_w


def _flatten_for_pca(feature_map: torch.Tensor, max_points: int = 20000) -> np.ndarray:
    """Return a (N, C) array sampled from a feature map for PCA."""

    fm = feature_map.detach().cpu().float()
    if fm.dim() != 3:
        raise ValueError("Expected 3D tensor (C, H, W) for PCA flattening")

    c, h, w = fm.shape
    samples = fm.permute(1, 2, 0).reshape(-1, c)
    total = samples.shape[0]
    if total > max_points:
        idx = np.random.choice(total, max_points, replace=False)
        samples = samples[idx]
    return samples.numpy()


def _pca_2d(data: np.ndarray) -> np.ndarray:
    """Compute first two principal components using SVD."""

    data = data - data.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(data, full_matrices=False)
    components = vt[:2].T
    return data @ components


def _plot_attention_pca(
    flattened_pairs: List[Tuple[np.ndarray, np.ndarray]],
    output_path: str,
):
    """Plot PCA overlays for each attention gate (before vs after)."""

    if not flattened_pairs:
        print("No attention gates found; skipping PCA plot.")
        return

    num_layers = len(flattened_pairs)
    fig, axes = plt.subplots(1, num_layers, figsize=(5 * num_layers + 1, 5))
    if num_layers == 1:
        axes = [axes]

    legend_shown = False

    for idx, (before, after) in enumerate(flattened_pairs):
        combo = np.concatenate([before, after], axis=0)
        coords = _pca_2d(combo)
        before_coords = coords[: before.shape[0]]
        after_coords = coords[before.shape[0] :]

        ax = axes[idx]
        ax.scatter(
            before_coords[:, 0],
            before_coords[:, 1],
            s=6,
            alpha=0.35,
            label="Before gate" if not legend_shown else None,
            color="#1f77b4",
        )
        ax.scatter(
            after_coords[:, 0],
            after_coords[:, 1],
            s=6,
            alpha=0.35,
            label="After gate" if not legend_shown else None,
            color="#ff7f0e",
        )
        legend_shown = True
        ax.set_title(f"Attention Gate {idx + 1}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, alpha=0.2)

    axes[0].legend(loc="upper right")
    fig.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close(fig)
    print(f"Saved attention PCA plot to {output_path}")


def attention_pca(
    checkpoint: str,
    tile_manifest: str,
    device: str = "cpu",
    sample_idx: int = 0,
    use_bf16: bool = False,
    model_name: str | None = None,
    max_points: int = 20000,
    output_path: str = "attention_pca.png",
):
    """Run a forward pass, capture attention gate features, and plot PCA overlays."""

    device = torch.device(device)

    ds = TiledCryoDataset(tile_manifest)
    if sample_idx >= len(ds):
        raise IndexError(
            f"sample_idx={sample_idx} out of range for dataset size {len(ds)}"
        )

    mg_map = _group_indices_by_micrograph(ds)
    target_row = ds.df.iloc[sample_idx]
    target_name = str(target_row["micrograph_name"])
    tile_indices = mg_map[target_name]

    ckpt = torch.load(checkpoint, map_location=device)
    resolved_model = model_name or ckpt.get("model_name", "enhanced-unet")
    model = get_model(resolved_model, in_channels=1, out_channels=1)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    gates = [m for m in model.modules() if isinstance(m, AttentionGate)]
    attn_store: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [list() for _ in gates]
    handles = []

    def _make_hook(g_idx: int):
        def _attn_hook(module: AttentionGate, inputs, output):
            skip = inputs[0]
            attn_store[g_idx].append((skip.detach().cpu(), output.detach().cpu()))

        return _attn_hook

    for i, mod in enumerate(gates):
        handles.append(mod.register_forward_hook(_make_hook(i)))

    if use_bf16:
        try:
            from .utils import get_autocast_device_type

            dev_type = get_autocast_device_type(device)
            if dev_type is None:
                raise RuntimeError("Unsupported device for BF16 autocast")
            autocast_ctx = torch.amp.autocast(
                device_type=dev_type, dtype=torch.bfloat16
            )
        except Exception:
            print(
                f"Warning: BF16 autocast requested but not supported on device {device}; disabling autocast."
            )
            autocast_ctx = nullcontext()
    else:
        autocast_ctx = nullcontext()

    with torch.no_grad(), autocast_ctx:
        for idx in tile_indices:
            x_tile, _, _ = ds[idx]
            x_in = x_tile.unsqueeze(0).to(device=device, dtype=torch.float32)
            _ = model(x_in)

    for h in handles:
        h.remove()

    flattened_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for pair_list in attn_store:
        before_list: List[np.ndarray] = []
        after_list: List[np.ndarray] = []
        for skip, out in pair_list:
            before_list.append(_flatten_for_pca(skip, max_points=max_points))
            after_list.append(_flatten_for_pca(out, max_points=max_points))

        if not before_list:
            continue

        before_cat = np.concatenate(before_list, axis=0)
        after_cat = np.concatenate(after_list, axis=0)

        total = before_cat.shape[0]
        if total > max_points:
            idxs = np.random.choice(total, max_points, replace=False)
            before_cat = before_cat[idxs]
            after_cat = after_cat[idxs]

        flattened_pairs.append((before_cat, after_cat))

    _plot_attention_pca(flattened_pairs, output_path=output_path)


def visualize_sample_prediction(
    checkpoint: str,
    tile_manifest: str,
    device: str = "cpu",
    sample_idx: int = 0,
    downsample: int = 1,
    use_bf16: bool = False,
    model_name: str | None = None,
    output_path: str = "prediction_visualization.png",
):
    """Visualize input, ground truth, and model prediction for a single sample."""

    device = torch.device(device)

    ds = TiledCryoDataset(tile_manifest)
    if sample_idx >= len(ds):
        raise IndexError(
            f"sample_idx={sample_idx} out of range for dataset size {len(ds)}"
        )

    mg_map = _group_indices_by_micrograph(ds)
    target_row = ds.df.iloc[sample_idx]
    target_name = str(target_row["micrograph_name"])
    tile_indices = mg_map[target_name]

    metas: List[dict] = []
    for idx in tile_indices:
        _, _, m = ds[idx]
        metas.append(m)
    H, W = _canvas_shape(metas)

    img_accum = np.zeros((H, W), dtype=np.float32)
    img_weight = np.zeros((H, W), dtype=np.float32)
    gt_accum = np.zeros((H, W), dtype=np.float32)
    gt_weight = np.zeros((H, W), dtype=np.float32)
    pred_accum = np.zeros((H, W), dtype=np.float32)
    pred_weight = np.zeros((H, W), dtype=np.float32)

    ckpt = torch.load(checkpoint, map_location=device)
    resolved_model = model_name or ckpt.get("model_name", "enhanced-unet")
    model = get_model(resolved_model, in_channels=1, out_channels=1)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    if use_bf16:
        try:
            from .utils import get_autocast_device_type

            dev_type = get_autocast_device_type(device)
            if dev_type is None:
                raise RuntimeError("Unsupported device for BF16 autocast")
            autocast_ctx = torch.amp.autocast(
                device_type=dev_type, dtype=torch.bfloat16
            )
        except Exception:
            print(
                f"Warning: BF16 autocast requested but not supported on device {device}; disabling autocast."
            )
            autocast_ctx = nullcontext()
    else:
        autocast_ctx = nullcontext()

    for idx in tile_indices:
        x_tile, y_tile, meta = ds[idx]
        y0 = int(meta["y0"])
        x0 = int(meta["x0"])
        th = int(meta["height"])
        tw = int(meta["width"])

        # Tiles are stored as bfloat16; cast to float32 before NumPy conversion for matplotlib.
        x_np = x_tile.float().squeeze().cpu().numpy().astype(np.float32)
        y_np = y_tile.float().squeeze().cpu().numpy().astype(np.float32)

        stitch_tiles(img_accum, img_weight, x_np[:th, :tw], y0, x0)
        stitch_tiles(gt_accum, gt_weight, y_np[:th, :tw], y0, x0)

        x_in = x_tile.unsqueeze(0).to(device=device, dtype=torch.float32)
        with torch.no_grad(), autocast_ctx:
            pred_logits = model(x_in)
            pred = torch.sigmoid(pred_logits).squeeze().cpu()
            if pred.dtype in (torch.bfloat16, torch.float16):
                pred = pred.to(torch.float32)
            pred_np = pred.numpy()

        stitch_tiles(pred_accum, pred_weight, pred_np[:th, :tw], y0, x0)

    img_full = np.divide(img_accum, np.maximum(img_weight, 1e-6))
    gt_full = np.divide(gt_accum, np.maximum(gt_weight, 1e-6))
    pred_full = np.divide(pred_accum, np.maximum(pred_weight, 1e-6))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: denoised micrograph
    axes[0].imshow(img_full, cmap="gray", origin="lower", interpolation="nearest")
    axes[0].set_title("Denoised Graph")
    axes[0].axis("off")

    # Panel 2: predicted heatmap
    axes[1].imshow(
        pred_full,
        cmap="viridis",
        vmin=0,
        vmax=1,
        origin="lower",
        interpolation="nearest",
    )
    axes[1].set_title("Predicted Heatmap")
    axes[1].axis("off")

    box_size = float(target_row.get("box_size", 128.0))
    pred_min_dist = max(1, int((box_size / max(1, downsample)) / 2))
    pred_peaks = extract_peaks(pred_full, threshold=0.5, min_distance=pred_min_dist)
    if pred_peaks:
        px, py = zip(*pred_peaks)
        axes[1].scatter(px, py, c="red", s=10, marker="x")

    fig.colorbar(
        plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=0, vmax=1)),
        ax=axes[1],
        fraction=0.046,
        pad=0.04,
    )

    # Panel 3: denoised micrograph with picked particles highlighted
    axes[2].imshow(img_full, cmap="gray", origin="lower", interpolation="nearest")
    axes[2].set_title(
        "Denoised Graph overlay with circles circling the particles picked"
    )
    axes[2].axis("off")
    if pred_peaks:
        import matplotlib.patches as patches

        radius = float(box_size) / max(1, downsample) / 2.0
        for cx, cy in pred_peaks:
            circ = patches.Circle(
                (cx, cy),
                radius=radius,
                linewidth=1.0,
                edgecolor="cyan",
                facecolor="none",
                alpha=0.8,
            )
            axes[2].add_patch(circ)

    fig.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)
    print(f"Saved prediction visualization to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        required=False,
        help="Target dataset directory (required for full inference; optional if only running viz/PCA)",
    )
    parser.add_argument(
        "--output-star", default="output/pred_result.star", help="Output STAR file"
    )
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--boxsize-csv", default="autodl-tmp/boxsize.csv")
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--bf16",
        dest="bf16",
        action="store_true",
        default=True,
        help="Enable bfloat16 autocast (default)",
    )
    parser.add_argument(
        "--no-bf16", dest="bf16", action="store_false", help="Disable bfloat16 autocast"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model architecture to use. Defaults to checkpoint metadata (options: {', '.join(available_models())}).",
    )
    parser.add_argument(
        "--viz-sample",
        action="store_true",
        help="Run single-sample prediction visualization (input/GT/pred).",
    )
    parser.add_argument(
        "--tile-manifest",
        type=str,
        help="CSV manifest for tiled micrographs (required for viz/PCA).",
    )
    parser.add_argument(
        "--viz-sample-idx",
        type=int,
        default=0,
        help="Sample index for visualization.",
    )
    parser.add_argument(
        "--viz-output",
        type=str,
        default="prediction_visualization.png",
        help="Output path for prediction visualization image.",
    )
    parser.add_argument(
        "--pca-attn",
        action="store_true",
        help="Run attention gate PCA scatter (before vs after).",
    )
    parser.add_argument(
        "--pca-output",
        type=str,
        default="attention_pca.png",
        help="Output path for attention PCA plot.",
    )
    parser.add_argument(
        "--pca-max-points",
        type=int,
        default=20000,
        help="Max spatial samples per gate for PCA.",
    )
    args = parser.parse_args()

    if args.model and args.model not in available_models():
        raise ValueError(
            f"Unknown model '{args.model}'. Choose from: {', '.join(available_models())}"
        )

    out_dir = os.path.dirname(args.output_star)
    if out_dir != "":
        os.makedirs(out_dir, exist_ok=True)

    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    resolved_model = args.model or ckpt.get("model_name", "enhanced-unet")
    model = get_model(resolved_model, in_channels=1, out_channels=1)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    from .utils import get_autocast_device_type

    autocast_dev = get_autocast_device_type(device)
    if args.bf16:
        if autocast_dev is None:
            print(
                f"Warning: BF16 requested but device {device} not recognized/supported; autocast disabled."
            )
            autocast_ctx = nullcontext()
        else:
            print(f"Using BF16 autocast for inference (autocast_device={autocast_dev})")
            try:
                autocast_ctx = torch.amp.autocast(
                    device_type=autocast_dev, dtype=torch.bfloat16
                )
            except Exception:
                print(
                    f"Warning: BF16 autocast requested but not supported on device {device}; disabling autocast."
                )
                autocast_ctx = nullcontext()
    else:
        autocast_ctx = nullcontext()

    run_inference = args.input_dir is not None
    if not run_inference and not (args.viz_sample or args.pca_attn):
        raise ValueError(
            "--input-dir is required unless running only --viz-sample or --pca-attn"
        )

    if run_inference:
        try:
            box_map = read_boxsize_csv(args.boxsize_csv) if args.boxsize_csv else {}
        except FileNotFoundError:
            print(
                f"Warning: boxsize CSV not found at {args.boxsize_csv}; falling back to defaults."
            )
            box_map = {}
        micrograph_dir = os.path.join(args.input_dir, "micrograph")
        mrc_list = find_mrc_list(micrograph_dir)

        all_rows = []

        for mrc_path in tqdm(mrc_list, desc="Inference", dynamic_ncols=True):
            img_name = os.path.basename(mrc_path)
            img = load_mrc(mrc_path)
            h, w = img.shape

            prob_accum = np.zeros((h, w), dtype=np.float32)
            prob_weight = np.zeros((h, w), dtype=np.float32)

            ys, xs = generate_tiles(
                h, w, tile_size=args.tile_size, overlap=args.overlap
            )

            with torch.no_grad():
                for y in ys:
                    for x in xs:
                        original_patch = img[
                            y : y + args.tile_size, x : x + args.tile_size
                        ]
                        patch = preprocess_image_for_tile(original_patch)

                        # Pad if needed
                        ph, pw = patch.shape
                        if ph < args.tile_size or pw < args.tile_size:
                            pad_h = args.tile_size - ph
                            pad_w = args.tile_size - pw
                            patch = np.pad(
                                patch, ((0, pad_h), (0, pad_w)), mode="reflect"
                            )

                        inp = (
                            torch.from_numpy(patch)
                            .unsqueeze(0)
                            .unsqueeze(0)
                            .float()
                            .to(device)
                        )

                        with autocast_ctx:
                            out = model(inp)
                            out = torch.sigmoid(out)

                        out_np = out.squeeze().cpu().numpy()
                        out_np = out_np[:ph, :pw]

                        stitch_tiles(prob_accum, prob_weight, out_np, y, x)

            prob_map = prob_accum / np.maximum(prob_weight, 1e-6)

            name_parts = os.path.splitext(img_name)[0].split("_")
            if len(name_parts) >= 3:
                dataset_id = "-".join(name_parts[1:3])
            else:
                dataset_id = name_parts[0]

            box_size = float(box_map.get(dataset_id, 180.0))
            min_dist = max(1, int(box_size / 2))

            peaks = extract_peaks(
                prob_map, min_distance=min_dist, threshold=args.threshold
            )
            for x_ds, y_ds in peaks:
                all_rows.append(
                    {
                        "rlnMicrographName": img_name,
                        "rlnCoordinateX": float(x_ds),
                        "rlnCoordinateY": float(y_ds),
                        "rlnAutopickFigureOfMerit": float(
                            prob_map[int(y_ds), int(x_ds)]
                        ),
                        "rlnImageSize": 128,
                    }
                )

        df = pd.DataFrame(all_rows)
        starfile.write({"particles": df}, args.output_star, overwrite=True)
        print(f"Saved inference results to {args.output_star}")

    if args.viz_sample:
        if not args.tile_manifest:
            raise ValueError("--tile-manifest is required for visualization")
        visualize_sample_prediction(
            checkpoint=args.checkpoint,
            tile_manifest=args.tile_manifest,
            device=args.device,
            sample_idx=args.viz_sample_idx,
            downsample=1,
            use_bf16=args.bf16,
            model_name=args.model,
            output_path=args.viz_output,
        )

    if args.pca_attn:
        if not args.tile_manifest:
            raise ValueError("--tile-manifest is required for attention PCA")
        attention_pca(
            checkpoint=args.checkpoint,
            tile_manifest=args.tile_manifest,
            device=args.device,
            sample_idx=args.viz_sample_idx,
            use_bf16=args.bf16,
            model_name=args.model,
            max_points=args.pca_max_points,
            output_path=args.pca_output,
        )
