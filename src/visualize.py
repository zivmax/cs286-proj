from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from .data_loader import CryoCRABDataset, TiledCryoDataset
from .evaluate import extract_peaks
from .utils import find_mrc_mapping, load_mrc


def visualize(
    val_star: str,
    image_dir: str,
    output_path: str = "visualization.png",
    sample_idx: int = 42,
):
    """Visualize a micrograph and its ground truth heatmap (no model inference)."""

    ds = CryoCRABDataset(val_star, image_dir)
    print(f"Dataset contains {len(ds)} micrographs.")
    if sample_idx >= len(ds):
        raise IndexError(
            f"sample_idx={sample_idx} out of range for dataset size {len(ds)}"
        )

    print(f"Visualizing sample index: {sample_idx}")
    x, y, meta = ds[sample_idx]
    x_np = x.squeeze().numpy()
    y_np = y.squeeze().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Input micrograph
    axes[0].imshow(x_np, cmap="gray", origin="lower", interpolation="nearest")
    axes[0].set_title("Input Micrograph")
    axes[0].axis("off")

    import matplotlib.patches as patches

    coords = meta.get("dscoords", [])
    print(f"{len(coords)} coords found.")
    box_size = meta["box_size"]
    radius = float(box_size) / 2.0

    for cx, cy in coords:
        circ = patches.Circle(
            (cx, cy),
            radius=radius,
            linewidth=1.0,
            edgecolor="cyan",
            facecolor="none",
            alpha=0.8,
        )
        axes[0].add_patch(circ)

    print(f"Radius of boxes in visualization: {radius} pixels")
    print(f"Image size:  x: {x_np.shape}, y: {y_np.shape}")

    # Ground truth heatmap
    axes[1].imshow(
        y_np, cmap="viridis", vmin=0, vmax=1, origin="lower", interpolation="nearest"
    )
    axes[1].set_title("Ground Truth Heatmap")
    axes[1].axis("off")
    true_peaks = extract_peaks(y_np, threshold=0.1, min_distance=1)
    if true_peaks:
        tx, ty = zip(*true_peaks)
        axes[1].scatter(tx, ty, c="red", s=10, marker="x")

    fig.tight_layout()
    plt.savefig(output_path)
    print(f"Saved visualization to {output_path}")


def visualize_tile_sample(
    tile_manifest: str | Sequence[str],
    sample_idx: int = 0,
    output_path: str = "tile_visualization.png",
):
    """Visualize a single pre-tiled sample (tile + ground-truth heatmap)."""

    ds = TiledCryoDataset(tile_manifest)
    if sample_idx < 0 or sample_idx >= len(ds):
        raise IndexError(
            f"sample_idx={sample_idx} out of range for dataset size {len(ds)}"
        )

    x, y, meta = ds[sample_idx]
    x_np = x.float().squeeze().numpy()
    y_np = y.float().squeeze().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    title = f"Tile {sample_idx} — {meta.get('micrograph_name', 'unknown')}"

    axes[0].imshow(x_np, cmap="gray", origin="lower", interpolation="nearest")
    axes[0].set_title(title)
    axes[0].axis("off")

    axes[1].imshow(
        y_np, cmap="viridis", vmin=0, vmax=1, origin="lower", interpolation="nearest"
    )
    axes[1].set_title("Ground Truth Heatmap")
    axes[1].axis("off")

    fig.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"Saved tile visualization to {output_path}")


def visualize_raw_and_tiles(
    micrograph_name: str,
    raw_root: str,
    data_root: str,
    output_path: str = "raw_tiles.png",
    grid_size: int = 4,
):
    """
    Visualize raw micrograph on the left and its tiles on the right.
    """
    # 1. Load Raw Micrograph
    print(f"Searching for {micrograph_name} in {raw_root}...")
    raw_map = find_mrc_mapping(raw_root)
    if micrograph_name not in raw_map:
        raise FileNotFoundError(f"Micrograph {micrograph_name} not found in {raw_root}")

    raw_path = raw_map[micrograph_name]
    print(f"Loading raw micrograph from {raw_path}")
    raw_img = load_mrc(raw_path)

    # 2. Load Tiles
    manifests = _discover_manifests(data_root)
    print(f"Loading manifests from {data_root}...")
    ds = TiledCryoDataset(manifests)

    # Filter for this micrograph
    df = ds.df
    if "micrograph_name" not in df.columns:
        raise ValueError("Manifests do not contain 'micrograph_name' column")

    tile_rows = df[df["micrograph_name"] == micrograph_name]

    if len(tile_rows) == 0:
        raise ValueError(f"No tiles found for {micrograph_name}")

    print(f"Found {len(tile_rows)} tiles for {micrograph_name}")

    # Sort tiles by y0, x0
    tile_rows = tile_rows.sort_values(by=["y0", "x0"])
    indices = tile_rows.index.tolist()

    # 3. Plot
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])

    # Left: Raw
    ax_raw = fig.add_subplot(gs[0])
    ax_raw.imshow(raw_img, cmap="gray", origin="lower", interpolation="nearest")
    ax_raw.axis("off")

    # Right: Grid of tiles
    n_tiles = len(indices)
    cols = grid_size
    rows = (n_tiles + cols - 1) // cols

    gs_right = gs[1].subgridspec(rows, cols, wspace=0.05, hspace=0.05)

    for i, idx in enumerate(indices):
        r = i // cols
        c = i % cols

        ax_tile = fig.add_subplot(gs_right[r, c])

        # Load tile using dataset
        tile_x, tile_y, meta = ds[idx]
        tile_np = tile_x.float().squeeze().numpy()

        ax_tile.imshow(tile_np, cmap="gray", origin="lower", interpolation="nearest")
        ax_tile.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved visualization to {output_path}")


def _discover_manifests(data_root: str | Path) -> list[str]:
    """Find manifest CSVs under data_root, preferring eval/val splits."""

    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"data_root does not exist: {root}")

    patterns = [
        "manifest_eval.csv",
        "manifest_val.csv",
        "manifest_train.csv",
        "manifest_*.csv",
    ]

    for pattern in patterns:
        matches = sorted(root.rglob(pattern))
        if matches:
            return [m.as_posix() for m in matches]

    raise FileNotFoundError(f"No manifest CSVs found under {root}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Visualize a tiled Cryo-EM sample from manifest files",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/tiled",
        help="Root directory containing manifest_*.csv files",
    )
    parser.add_argument(
        "--output", type=str, default="visualization.png", help="Output image path"
    )
    parser.add_argument(
        "--sample-idx",
        type=int,
        default=0,
        help="Dataset index to visualize/analyze",
    )
    parser.add_argument(
        "--micrograph-name",
        type=str,
        default=None,
        help="Name of the raw micrograph to visualize (enables raw+tiles mode)",
    )
    parser.add_argument(
        "--raw-root",
        type=str,
        default="data/raw",
        help="Root directory containing raw micrographs",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=5,
        help="Number of columns for the tile grid",
    )
    args = parser.parse_args()

    if args.micrograph_name:
        visualize_raw_and_tiles(
            micrograph_name=args.micrograph_name,
            raw_root=args.raw_root,
            data_root=args.data_root,
            output_path=args.output,
            grid_size=args.grid_size,
        )
    else:
        manifests = _discover_manifests(args.data_root)
        print(f"Using {len(manifests)} manifest(s) under {args.data_root}")
        for m in manifests:
            print(f"- {m}")

        visualize_tile_sample(
            tile_manifest=manifests,
            sample_idx=args.sample_idx,
            output_path=args.output,
        )
