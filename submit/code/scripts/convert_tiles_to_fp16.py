"""
Streamed conversion of tiled cryo-EM dataset to float16 (half precision) without duplicating the whole dataset.
- Works per-file: load -> cast to float16 -> write temp -> replace original.
- Supports npz manifests (image+heatmap stored together) and npy manifests (separate files).
- Note: NumPy does not support bfloat16 natively. float16 provides the same 2x compression.
  For normalized data (z-score), float16 is generally sufficient and often has better precision near zero than bfloat16.
"""

import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from tqdm import tqdm


def convert_npz(npz_path: Path) -> None:
    """Convert a single .npz tile to float16 in place."""
    # Ensure the temp file still ends with .npz so numpy doesn't append another suffix
    tmp_path = npz_path.with_name(npz_path.name + ".tmpfp16.npz")
    try:
        with np.load(npz_path) as data:
            image = data["image"].astype(np.float16)
            heatmap = data["heatmap"].astype(np.float16)
        np.savez_compressed(tmp_path, image=image, heatmap=heatmap)
        os.replace(tmp_path, npz_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def convert_npy(tile_path: Path, heatmap_path: Path) -> None:
    """Convert paired .npy tile and heatmap to float16 in place."""
    # Keep .npy suffix to avoid numpy appending another .npy
    tmp_tile = tile_path.with_name(tile_path.name + ".tmpfp16.npy")
    tmp_heat = heatmap_path.with_name(heatmap_path.name + ".tmpfp16.npy")
    try:
        tile = np.load(tile_path).astype(np.float16)
        heat = np.load(heatmap_path).astype(np.float16)
        np.save(tmp_tile, tile)
        np.save(tmp_heat, heat)
        os.replace(tmp_tile, tile_path)
        os.replace(tmp_heat, heatmap_path)
    finally:
        if tmp_tile.exists():
            tmp_tile.unlink(missing_ok=True)
        if tmp_heat.exists():
            tmp_heat.unlink(missing_ok=True)


def main(manifest_path: Path, workers: int | None) -> None:
    df = pd.read_csv(manifest_path)
    cols = set(df.columns)
    max_workers = workers or os.cpu_count() or 1

    if "npz_path" in cols:
        paths = df["npz_path"].astype(str)
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            list(
                tqdm(
                    ex.map(convert_npz, (Path(p) for p in paths)),
                    total=len(paths),
                    desc="convert npz->fp16",
                    dynamic_ncols=True,
                )
            )
    elif {"tile_path", "heatmap_path"} <= cols:
        tiles = df["tile_path"].astype(str)
        heats = df["heatmap_path"].astype(str)
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            list(
                tqdm(
                    ex.map(
                        convert_npy,
                        (Path(t) for t in tiles),
                        (Path(h) for h in heats),
                    ),
                    total=len(tiles),
                    desc="convert npy->fp16",
                    dynamic_ncols=True,
                )
            )
    else:
        raise ValueError("Manifest missing npz_path or tile_path/heatmap_path columns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert tiled dataset files to float16 in place (streamed, multiprocessing)"
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to manifest CSV (manifest_train.csv / manifest_eval.csv)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: CPU count)",
    )
    args = parser.parse_args()
    main(Path(args.manifest), workers=args.workers)
