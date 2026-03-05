"""
Loading and preprocessing utilities for cryo-EM micrograph datasets.
"""

import os
import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple
import numpy as np
import mrcfile
from scipy.ndimage import gaussian_filter
from skimage.transform import resize
import pandas as pd
import starfile
from tqdm import tqdm

from .utils import (
    load_mrc,
    find_mrc_list,
    parse_star_file,
    generate_tiles,
    make_gaussian_heatmap_local,
    read_boxsize_csv,
    find_mrc_mapping,
)
from .data_loader import micrograph_to_coords_from_star


def crop_single_image(image: np.ndarray, crop_size: int) -> np.ndarray:
    # Center-crop the image to crop_size x crop_size
    h, w = image.shape
    start_x = (w - crop_size) // 2
    start_y = (h - crop_size) // 2
    return image[start_y : start_y + crop_size, start_x : start_x + crop_size]


def downsample_image(image: np.ndarray, factor: int) -> np.ndarray:
    # Downsample the image
    if factor == 1 or factor <= 0:
        return image
    h, w = image.shape
    new_h, new_w = max(1, h // factor), max(1, w // factor)
    down = resize(
        image, (new_h, new_w), order=3, preserve_range=True, anti_aliasing=True
    )
    return down.astype(np.float32)


def butterworth_highpass(image: np.ndarray, cutoff_freq=0.02, order=4) -> np.ndarray:
    # 2D Fourier-based Butterworth high-pass
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2
    # Build a distance map
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol
    U, V = np.meshgrid(v, u)
    D = np.sqrt(U**2 + V**2)
    D = D / D.max()  # normalize
    H = 1.0 / (1.0 + (cutoff_freq / (D + 1e-12)) ** (2 * order))
    # It's a high-pass, so multiply
    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(fshift * H)))
    return filtered


def gaussian_lowpass(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    # Gaussian low-pass filter
    return gaussian_filter(image, sigma=sigma)


def percent_clip(image: np.ndarray, low_pct=1.5, high_pct=98.5) -> np.ndarray:
    # Clip the image at the given percentiles
    low = np.percentile(image, low_pct)
    high = np.percentile(image, high_pct)
    return np.clip(image, low, high)


def zscore(image: np.ndarray) -> np.ndarray:
    # Z-score normalization
    mu = np.mean(image)
    sigma = np.std(image)
    if sigma == 0:
        return image - mu
    return (image - mu) / sigma


def preprocess_image(
    image: np.ndarray,
    *,
    crop_size: int | None = None,
    downsample_factor: int = 1,
    sigma: float | None = None,
    cutoff: float | None = None,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
) -> np.ndarray:
    """Shared preprocessing pipeline used by both training and tiling paths."""

    img = image
    downsample_factor = max(1, int(downsample_factor))

    if crop_size:
        img = crop_single_image(img, crop_size)

    if downsample_factor > 1:
        img = downsample_image(img, downsample_factor)

    cutoff = 0.005 * downsample_factor if cutoff is None else cutoff
    sigma = 1.0 if sigma is None else sigma

    img = gaussian_lowpass(img, sigma=sigma)
    img = butterworth_highpass(img, cutoff_freq=cutoff, order=2)
    img = percent_clip(img, low_pct, high_pct)
    img = zscore(img)

    return img


def preprocess_micrograph(image: np.ndarray, downsample_factor: int) -> np.ndarray:
    """Full preprocessing pipeline for a single micrograph."""

    downsample_factor = max(1, downsample_factor)
    sigma = 6.0 / downsample_factor
    cutoff = 0.005 * downsample_factor

    return preprocess_image(
        image,
        crop_size=2048,
        downsample_factor=downsample_factor,
        sigma=sigma,
        cutoff=cutoff,
        low_pct=0.5,
        high_pct=99.5,
    )


def preprocess_star(
    src_path: str, original_shape: tuple, out_dir: str = "processed_dataset"
):
    """
    Process train.star and eval.star so that:
    - coordinates are updated after cropping the micrograph to 2048x2048
    - any particle whose coordinates fall outside the crop is removed
    """

    train_list = glob.glob(os.path.join(src_path, "**/*train*.star"), recursive=True)
    eval_list = glob.glob(os.path.join(src_path, "**/*eval.star"), recursive=True)

    if len(train_list) == 0:
        raise RuntimeError("No *train.star found")
    if len(eval_list) == 0:
        raise RuntimeError("No *eval.star found")

    train_star_path = train_list[0]
    eval_star_path = eval_list[0]

    print(train_star_path)

    train_df = parse_star_file(train_star_path)
    eval_df = parse_star_file(eval_star_path)

    def find_xy_columns(df):
        x_col = y_col = None
        for c in df.columns:
            lc = c.lower()
            if "x" in lc and "coordinate" in lc:
                x_col = c
            if "y" in lc and "coordinate" in lc:
                y_col = c
        if x_col is None or y_col is None:
            raise RuntimeError(
                f"Cannot find _rlnCoordinateX/Y in star columns: {df.columns}"
            )
        return x_col, y_col

    train_x, train_y = find_xy_columns(train_df)
    eval_x, eval_y = find_xy_columns(eval_df)

    original_h, original_w = original_shape
    crop_size = 2048

    start_x = (original_w - crop_size) // 2
    start_y = (original_h - crop_size) // 2

    end_x = start_x + crop_size
    end_y = start_y + crop_size

    # print(f"x_col: {train_x}, y_col: {train_y}")
    def process_df(df, x_col, y_col, downsample_factor=1):
        new_rows = []

        for _, row in df.iterrows():
            x = float(row[x_col])
            y = float(row[y_col])

            if not (start_x <= x < end_x and start_y <= y < end_y):
                continue

            row_new = row.copy()
            # Update coordinates
            row_new[x_col] = (x - start_x) / downsample_factor
            row_new[y_col] = (y - start_y) / downsample_factor
            new_rows.append(row_new)

        if len(new_rows) == 0:
            print("Warning: no particles remain after cropping!")

        new_df = pd.DataFrame(new_rows)
        return new_df

    train_new = process_df(train_df, train_x, train_y)
    eval_new = process_df(eval_df, eval_x, eval_y)

    os.makedirs(out_dir, exist_ok=True)

    new_train_star = os.path.join(out_dir, os.path.basename(train_star_path))
    new_eval_star = os.path.join(out_dir, os.path.basename(eval_star_path))

    starfile.write({"particles": train_new}, new_train_star, overwrite=True)
    starfile.write({"particles": eval_new}, new_eval_star, overwrite=True)

    print(f"original train: {train_df.shape}, new: {train_new.shape}")
    print(f"original eval: {eval_df.shape}, new: {eval_new.shape}")

    return


def preprocess_micrograph_no_resize(image: np.ndarray) -> np.ndarray:
    """Legacy compatibility wrapper to keep previous API intact."""

    return preprocess_image_for_tile(image)


def preprocess_image_for_tile(
    image: np.ndarray, tile_size: int | None = None
) -> np.ndarray:
    """Preprocess a micrograph without resizing so tiles stay at native resolution.

    We scale filter strengths based on how many downsamples would be needed to reach
    roughly one tile on the long dimension, keeping denoising consistent with the
    full-image path.
    """

    sigma_base = 1.5
    cutoff_base = 0.015

    sigma = sigma_base
    cutoff = cutoff_base

    return preprocess_image(
        image,
        crop_size=None,
        downsample_factor=1,
        sigma=sigma,
        cutoff=cutoff,
        low_pct=1,
        high_pct=99.0,
    )


def tile_micrograph(
    image: np.ndarray,
    coords: List[Tuple[float, float]],
    tile_size: int = 1024,
    overlap: int = 256,
    box_size: float = 128.0,
) -> List[Dict[str, object]]:
    """Slice a micrograph into overlapping tiles and generate matching heatmaps."""

    h, w = image.shape
    ys, xs = generate_tiles(h, w, tile_size=tile_size, overlap=overlap)
    sigma = max(1.0, box_size / 6.0)

    tiles: List[Dict[str, object]] = []
    for y0 in ys:
        for x0 in xs:
            patch = image[y0 : y0 + tile_size, x0 : x0 + tile_size]
            ph_raw, pw_raw = patch.shape

            coords_in_tile = [
                (float(cx - x0), float(cy - y0))
                for cx, cy in coords
                if (x0 <= cx < x0 + pw_raw) and (y0 <= cy < y0 + ph_raw)
            ]

            heat = make_gaussian_heatmap_local(coords_in_tile, (ph_raw, pw_raw), sigma)

            top_trim = 0 if y0 == 0 else overlap // 2
            bottom_trim = 0 if (y0 + tile_size) >= h else overlap // 2
            left_trim = 0 if x0 == 0 else overlap // 2
            right_trim = 0 if (x0 + tile_size) >= w else overlap // 2

            bottom_trim = min(bottom_trim, max(0, ph_raw - top_trim))
            right_trim = min(right_trim, max(0, pw_raw - left_trim))

            valid_h = max(0, ph_raw - top_trim - bottom_trim)
            valid_w = max(0, pw_raw - left_trim - right_trim)

            if ph_raw < tile_size or pw_raw < tile_size:
                pad_h = tile_size - ph_raw
                pad_w = tile_size - pw_raw
                patch = np.pad(patch, ((0, pad_h), (0, pad_w)), mode="reflect")
                heat = np.pad(heat, ((0, pad_h), (0, pad_w)), mode="constant")

            tiles.append(
                {
                    "image": patch.astype(np.float32),
                    "heatmap": heat.astype(np.float32),
                    "y0": int(y0),
                    "x0": int(x0),
                    "height": int(ph_raw),
                    "width": int(pw_raw),
                    "micrograph_height": int(h),
                    "micrograph_width": int(w),
                    "tile_size": int(tile_size),
                    "overlap": int(overlap),
                    "trim_top": int(top_trim),
                    "trim_bottom": int(bottom_trim),
                    "trim_left": int(left_trim),
                    "trim_right": int(right_trim),
                    "valid_height": int(valid_h),
                    "valid_width": int(valid_w),
                    "num_particles": int(len(coords_in_tile)),
                }
            )

    return tiles


def _process_micrograph_task(
    mg_name: str,
    coords: List[Tuple[float, float]],
    mrc_path: str,
    out_tile_dir: str,
    tile_size: int,
    overlap: int,
    box_size: float,
    dataset_id: str,
    split_name: str,
    enable_tiling: bool = True,
    downsample_factor: int = 1,
) -> List[Dict[str, object]]:
    """Worker task to process one micrograph and write compressed tiles."""

    raw = load_mrc(mrc_path)

    # Downsample full micrograph first so preprocessing and tiling happen at the same resolution
    if downsample_factor > 1:
        raw = downsample_image(raw, downsample_factor)
        coords = [
            (float(cx) / downsample_factor, float(cy) / downsample_factor)
            for cx, cy in coords
        ]
        box_size = box_size / float(downsample_factor)

    processed = preprocess_image_for_tile(raw, tile_size=tile_size if enable_tiling else None)
    manifest_rows: List[Dict[str, object]] = []
    base = os.path.splitext(mg_name)[0]

    if enable_tiling:
        tiles = tile_micrograph(
            processed,
            coords,
            tile_size=tile_size,
            overlap=overlap,
            box_size=box_size,
        )

        for tile in tiles:
            fname = f"{base}__y{tile['y0']}_x{tile['x0']}.npz"
            npz_path = os.path.join(out_tile_dir, fname)
            # Normalize path format for manifest: use forward slashes
            npz_path = str(npz_path).replace("\\", "/")

            np.savez_compressed(
                npz_path,
                image=tile["image"].astype(np.float32),
                heatmap=tile["heatmap"].astype(np.float32),
            )

            manifest_rows.append(
                {
                    "npz_path": npz_path,
                    "micrograph_name": mg_name,
                    "dataset_id": dataset_id,
                    "split": split_name,
                    "downsample_factor": downsample_factor,
                    "y0": tile["y0"],
                    "x0": tile["x0"],
                    "height": tile["height"],
                    "width": tile["width"],
                    "micrograph_height": tile["micrograph_height"],
                    "micrograph_width": tile["micrograph_width"],
                    "tile_size": tile["tile_size"],
                    "overlap": tile["overlap"],
                    "trim_top": tile["trim_top"],
                    "trim_bottom": tile["trim_bottom"],
                    "trim_left": tile["trim_left"],
                    "trim_right": tile["trim_right"],
                    "valid_height": tile["valid_height"],
                    "valid_width": tile["valid_width"],
                    "box_size": box_size,
                    "num_particles": tile["num_particles"],
                }
            )
    else:
        sigma = max(1.0, box_size / 6.0)
        heatmap = make_gaussian_heatmap_local(coords, processed.shape, sigma)

        fname = f"{base}__full.npz"
        npz_path = os.path.join(out_tile_dir, fname)
        # Normalize path format for manifest: use forward slashes
        npz_path = str(npz_path).replace("\\", "/")

        np.savez_compressed(
            npz_path,
            image=processed.astype(np.float32),
            heatmap=heatmap.astype(np.float32),
        )

        h, w = processed.shape
        manifest_rows.append(
            {
                "npz_path": npz_path,
                "micrograph_name": mg_name,
                "dataset_id": dataset_id,
                "split": split_name,
                "downsample_factor": downsample_factor,
                "y0": 0,
                "x0": 0,
                "height": h,
                "width": w,
                "micrograph_height": h,
                "micrograph_width": w,
                "tile_size": max(h, w),
                "overlap": 0,
                "trim_top": 0,
                "trim_bottom": 0,
                "trim_left": 0,
                "trim_right": 0,
                "valid_height": h,
                "valid_width": w,
                "box_size": box_size,
                "num_particles": len(coords),
            }
        )

    return manifest_rows


def main(
    src_dir: str,
    out_dir: str = "preprocessed_tiles",
    tile_size: int = 1024,
    overlap: int = 256,
    boxsize_csv: str | None = "data/boxsize.csv",
    default_box_size: float = 128.0,
    seed: int = 0,
    workers: int | None = None,
    enable_tiling: bool = True,
    downsample_factor: int = 1,
    debug_one: bool = False,
    debug_idx: int = 0,
    debug_output: str | None = None,
):
    import random

    random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    # Ensure the factor is at least 1 to avoid accidental upscaling or zero division
    downsample_factor = max(1, int(downsample_factor))

    try:
        box_map = read_boxsize_csv(boxsize_csv) if boxsize_csv else {}
    except FileNotFoundError:
        print(
            f"Warning: boxsize CSV not found at {boxsize_csv}; using default {default_box_size}."
        )
        box_map = {}

    # Support passing either a directory containing `empiar_*` datasets or a single `empiar_*` directory.
    src_dir_norm = os.path.normpath(src_dir)
    if os.path.isdir(src_dir_norm) and os.path.basename(src_dir_norm).startswith("empiar_"):
        # User passed a single dataset directory
        empiar_list = [os.path.basename(src_dir_norm)]
        src_root_dir = os.path.dirname(src_dir_norm)
    else:
        src_root_dir = src_dir
        empiar_list = [
            d
            for d in os.listdir(src_root_dir)
            if os.path.isdir(os.path.join(src_root_dir, d)) and d.startswith("empiar_")
        ]

    if len(empiar_list) == 0:
        tqdm.write(f"No empiar_* datasets found under {src_root_dir}; nothing to do.")
        return

    for empiar_id in tqdm(empiar_list, desc="Datasets", dynamic_ncols=True):
        empiar_path = os.path.join(src_root_dir, empiar_id)

        dataset_id = empiar_id.replace("_", "-")
        image_dir = os.path.join(empiar_path, "micrograph")
        mrc_map = find_mrc_mapping(image_dir)
        if len(mrc_map) == 0:
            tqdm.write(f"Skipping {empiar_id}: no .mrc files in {image_dir}")
            continue

        out_empiar_dir = os.path.join(out_dir, empiar_id)
        os.makedirs(out_empiar_dir, exist_ok=True)

        train_list = glob.glob(
            os.path.join(empiar_path, "**/*train*.star"), recursive=True
        )
        eval_list = glob.glob(
            os.path.join(empiar_path, "**/*eval*.star"), recursive=True
        )

        splits = {
            "train": train_list[0] if len(train_list) > 0 else None,
            "eval": eval_list[0] if len(eval_list) > 0 else None,
        }

        for split_name, star_path in splits.items():
            if star_path is None:
                tqdm.write(
                    f"Warning: missing {split_name} STAR for {empiar_id}; skipping split"
                )
                continue

            star_df = parse_star_file(star_path)
            mg_to_coords = micrograph_to_coords_from_star(star_df)

            out_tile_dir = os.path.join(out_empiar_dir, "tiles", split_name)
            os.makedirs(out_tile_dir, exist_ok=True)

            manifest_rows: List[Dict[str, object]] = []

            mg_items = list(mg_to_coords.items())
            planned = []
            for mg_name, coords in mg_items:
                if mg_name not in mrc_map:
                    tqdm.write(
                        f"Warning: micrograph {mg_name} listed in STAR but not found; skipping"
                    )
                    continue

                coords_list = [(float(cx), float(cy)) for cx, cy in coords]
                planned.append((mg_name, coords_list))

            if debug_one and len(planned) > 0:
                idx = max(0, min(debug_idx, len(planned) - 1))
                planned = [planned[idx]]
                tqdm.write(
                    f"[debug] restricting to single micrograph idx={idx} ({planned[0][0]}) for split {split_name}"
                )

            if len(planned) == 0:
                tqdm.write(
                    f"Warning: no usable micrographs for {empiar_id} {split_name}"
                )
                continue

            max_workers = workers or os.cpu_count() or 1
            futures = []
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                for mg_name, coords in planned:
                    box_size = float(box_map.get(dataset_id, default_box_size))
                    futures.append(
                        executor.submit(
                            _process_micrograph_task,
                            mg_name,
                            coords,
                            mrc_map[mg_name],
                            out_tile_dir,
                            tile_size,
                            overlap,
                            box_size,
                            dataset_id,
                            split_name,
                            enable_tiling,
                            downsample_factor,
                        )
                    )

                for fut in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc=f"{empiar_id}:{split_name}",
                    leave=False,
                    dynamic_ncols=True,
                ):
                    manifest_rows.extend(fut.result())

            if len(manifest_rows) == 0:
                tqdm.write(
                    f"Warning: no tiles generated for {empiar_id} split {split_name}"
                )
                continue

            manifest_df = pd.DataFrame(manifest_rows)
            manifest_path = os.path.join(out_empiar_dir, f"manifest_{split_name}.csv")
            manifest_df.to_csv(manifest_path, index=False)
            summary_label = "tiles" if enable_tiling else "micrographs"
            tqdm.write(
                f"[{empiar_id}] {split_name}: saved {len(manifest_rows)} {summary_label} -> {manifest_path}"
            )

            if debug_one and debug_output:
                try:
                    row0 = manifest_rows[0]
                    npz_path = os.path.normpath(row0["npz_path"])
                    with np.load(npz_path) as data:
                        img = data["image"]
                        heat = data["heatmap"]
                    import matplotlib.pyplot as plt

                    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
                    axes[0].imshow(img, cmap="gray", origin="lower", interpolation="nearest")
                    axes[0].set_title("Tile image")
                    axes[0].axis("off")
                    axes[1].imshow(
                        heat,
                        cmap="viridis",
                        vmin=0,
                        vmax=1,
                        origin="lower",
                        interpolation="nearest",
                    )
                    axes[1].set_title("Tile heatmap")
                    axes[1].axis("off")
                    fig.tight_layout()
                    # If debug_output is a bare folder name (no extension), treat it as a directory
                    root, ext = os.path.splitext(debug_output)
                    safe_mg = os.path.splitext(row0.get("micrograph_name", "mg"))[0]

                    if ext == "":
                        # debug_output is a directory path; create it and save per-dataset/split/micrograph
                        debug_dir = debug_output
                        os.makedirs(debug_dir, exist_ok=True)
                        debug_path = os.path.join(debug_dir, f"{dataset_id}_{split_name}_{safe_mg}.png")
                    elif ext.lower() in (".png", ".jpg", ".jpeg", ".pdf"):
                        # Explicit file path given (possibly with directory)
                        debug_path = debug_output
                        debug_dir = os.path.dirname(debug_path)
                        if debug_dir:
                            os.makedirs(debug_dir, exist_ok=True)
                    else:
                        # Provided a stem with unrecognized extension; append our suffix and .png
                        debug_path = f"{root}_{dataset_id}_{split_name}_{safe_mg}.png"
                        debug_dir = os.path.dirname(debug_path)
                        if debug_dir:
                            os.makedirs(debug_dir, exist_ok=True)

                    plt.savefig(debug_path, dpi=200)
                    plt.close(fig)
                    tqdm.write(f"[debug] saved visualization to {debug_path}")
                except Exception as exc:  # noqa: BLE001
                    tqdm.write(f"[debug] failed to create visualization: {exc}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Offline tiling preprocessor: tiles, preprocesses, and generates heatmaps."
    )
    parser.add_argument(
        "--src-dir", required=True, help="Root directory with empiar_* datasets"
    )
    parser.add_argument(
        "--out-dir",
        default="preprocessed_tiles",
        help="Output directory for tiled dataset",
    )
    parser.add_argument(
        "--tile-size", type=int, default=1024, help="Tile size in pixels"
    )
    parser.add_argument(
        "--overlap", type=int, default=256, help="Overlap between adjacent tiles"
    )
    parser.add_argument(
        "--boxsize-csv",
        type=str,
        default="data/boxsize.csv",
        help="CSV mapping dataset_id to box_size",
    )
    parser.add_argument(
        "--default-box-size",
        type=float,
        default=128.0,
        help="Fallback box size if dataset not listed",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: CPU count)",
    )
    parser.add_argument(
        "--disable-tiling",
        dest="enable_tiling",
        action="store_false",
        help="Do not tile micrographs; output one preprocessed micrograph and heatmap per entry.",
    )
    parser.add_argument(
        "--downsample-factor",
        type=int,
        default=1,
        help="Downsample factor applied to full micrographs before preprocessing/tiling.",
    )
    parser.add_argument(
        "--debug-one",
        action="store_true",
        help="Process only one micrograph (per split) and optionally save a quick visualization.",
    )
    parser.add_argument(
        "--debug-idx",
        type=int,
        default=0,
        help="Index within the split to pick when --debug-one is set.",
    )
    parser.add_argument(
        "--debug-output",
        type=str,
        default=None,
        help="Path to save a debug visualization PNG when --debug-one is set.",
    )
    parser.set_defaults(enable_tiling=True)
    args = parser.parse_args()

    main(
        args.src_dir,
        out_dir=args.out_dir,
        tile_size=args.tile_size,
        overlap=args.overlap,
        boxsize_csv=args.boxsize_csv,
        default_box_size=args.default_box_size,
        seed=args.seed,
        workers=args.workers,
        enable_tiling=args.enable_tiling,
        downsample_factor=args.downsample_factor,
        debug_one=args.debug_one,
        debug_idx=args.debug_idx,
        debug_output=args.debug_output,
    )
