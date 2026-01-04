"""
Preprocessing script: Downsample by 2, no tiling, denoising, heatmap generation, save as fp16 compressed npz.
"""

import os
import glob
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from tqdm import tqdm

# Use relative imports assuming this script is run as a module (python -m src.preprocess_downsample)
from .utils import (
    load_mrc,
    find_mrc_mapping,
    parse_star_file,
    make_gaussian_heatmap_local,
    read_boxsize_csv,
)
from .data_loader import micrograph_to_coords_from_star
from .preprocess import (
    downsample_image,
    butterworth_highpass,
    gaussian_lowpass,
    percent_clip,
    zscore,
)

def preprocess_full_micrograph(
    image: np.ndarray, 
    downsample_factor: int = 4
) -> np.ndarray:
    """
    Preprocess the full micrograph:
    1. Downsample
    2. Denoise (Highpass + Lowpass)
    3. Normalize (Clip + Z-score)
    """
    img = image
    
    # 1. Downsample
    if downsample_factor > 1:
        img = downsample_image(img, downsample_factor)
    
    # Parameters adapted from src/preprocess.py
    # sigma and cutoff are adjusted for the downsampled resolution if we want to maintain similar physical scale filtering
    # In src/preprocess.py: sigma = 6.0 / downsample_factor, cutoff = 0.005 * downsample_factor
    sigma = 6.0 / downsample_factor
    cutoff = 0.005 * downsample_factor
    low_pct = 1.5
    high_pct = 98.5

    # 2. Denoise
    # Mock CTF correction via high-pass
    img = butterworth_highpass(img, cutoff_freq=cutoff, order=4)
    # Low-pass (denoising)
    img = gaussian_lowpass(img, sigma=sigma)

    # 3. Normalize
    img = percent_clip(img, low_pct, high_pct)
    img = zscore(img)

    return img

def _process_micrograph_task(
    mg_name: str,
    coords: List[Tuple[float, float]],
    mrc_path: str,
    out_dir: str,
    box_size: float,
    dataset_id: str,
    split_name: str,
    downsample_factor: int = 2,
) -> List[Dict[str, object]]:
    
    try:
        raw = load_mrc(mrc_path)
    except Exception as e:
        print(f"Error loading {mrc_path}: {e}")
        return []

    # Preprocess
    processed = preprocess_full_micrograph(raw, downsample_factor)
    
    # Adjust coordinates
    coords_downsampled = [(x / downsample_factor, y / downsample_factor) for x, y in coords]
    
    # Generate Heatmap
    # Box size also scales down
    box_size_downsampled = box_size / downsample_factor
    # Sigma for heatmap
    sigma_heatmap = max(1.0, box_size_downsampled / 6.0)
    
    heatmap = make_gaussian_heatmap_local(coords_downsampled, processed.shape, sigma_heatmap)
    
    # Save
    base = os.path.splitext(mg_name)[0]
    fname = f"{base}.npz"
    npz_path = os.path.join(out_dir, fname)
    # Normalize path format for manifest: use forward slashes
    npz_path = str(npz_path).replace("\\", "/")
    
    np.savez_compressed(
        npz_path,
        image=processed.astype(np.float16),
        heatmap=heatmap.astype(np.float16),
    )
    
    h, w = processed.shape
    
    return [{
        "npz_path": npz_path,
        "micrograph_name": mg_name,
        "dataset_id": dataset_id,
        "split": split_name,
        "height": h,
        "width": w,
        "original_height": raw.shape[0],
        "original_width": raw.shape[1],
        "downsample_factor": downsample_factor,
        "box_size": box_size_downsampled,
        "num_particles": len(coords),
    }]

def main():
    parser = argparse.ArgumentParser(description="Preprocess dataset: Downsample x2, No Tiling, Denoise, Heatmap, FP16 NPZ.")
    parser.add_argument("--src-dir", required=True, help="Root directory with empiar_* datasets")
    parser.add_argument("--out-dir", default="preprocessed_downsampled", help="Output directory")
    parser.add_argument("--boxsize-csv", default="data/boxsize.csv", help="CSV mapping dataset_id to box_size")
    parser.add_argument("--default-box-size", type=float, default=128.0, help="Fallback box size")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers")
    parser.add_argument("--downsample-factor", type=int, default=2, help="Downsample factor (default: 2)")
    
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    try:
        box_map = read_boxsize_csv(args.boxsize_csv) if args.boxsize_csv else {}
    except FileNotFoundError:
        print(f"Warning: boxsize CSV not found at {args.boxsize_csv}; using default {args.default_box_size}.")
        box_map = {}

    empiar_list = [
        d for d in os.listdir(args.src_dir)
        if os.path.isdir(os.path.join(args.src_dir, d)) and d.startswith("empiar_")
    ]
    
    for empiar_id in tqdm(empiar_list, desc="Datasets"):
        empiar_path = os.path.join(args.src_dir, empiar_id)
        dataset_id = empiar_id.replace("_", "-")
        
        image_dir = os.path.join(empiar_path, "micrograph")
        mrc_map = find_mrc_mapping(image_dir)
        
        if not mrc_map:
            continue
            
        out_empiar_dir = os.path.join(args.out_dir, empiar_id)
        os.makedirs(out_empiar_dir, exist_ok=True)
        
        train_list = glob.glob(os.path.join(empiar_path, "**/*train*.star"), recursive=True)
        eval_list = glob.glob(os.path.join(empiar_path, "**/*eval*.star"), recursive=True)
        
        splits = {
            "train": train_list[0] if train_list else None,
            "eval": eval_list[0] if eval_list else None,
        }
        
        # Build all tasks for this dataset and run them in one process pool
        planned: List[Tuple[str, str, List[Tuple[float, float]], str]] = []
        out_split_dirs: Dict[str, str] = {}
        for split_name, star_path in splits.items():
            if not star_path:
                continue

            star_df = parse_star_file(star_path)
            mg_to_coords = micrograph_to_coords_from_star(star_df)

            out_split_dir = os.path.join(out_empiar_dir, split_name)
            os.makedirs(out_split_dir, exist_ok=True)
            out_split_dirs[split_name] = out_split_dir

            for mg_name, coords in mg_to_coords.items():
                if mg_name not in mrc_map:
                    continue
                coords_list = [(float(cx), float(cy)) for cx, cy in coords]
                planned.append((split_name, mg_name, coords_list, out_split_dir))

        if not planned:
            continue

        max_workers = args.workers or os.cpu_count() or 1
        box_size = float(box_map.get(dataset_id, args.default_box_size))

        manifest_by_split: Dict[str, List[Dict[str, object]]] = {"train": [], "eval": []}

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for split_name, mg_name, coords, out_split_dir in planned:
                fut = executor.submit(
                    _process_micrograph_task,
                    mg_name,
                    coords,
                    mrc_map[mg_name],
                    out_split_dir,
                    box_size,
                    dataset_id,
                    split_name,
                    args.downsample_factor,
                )
                futures[fut] = split_name

            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"{empiar_id}:micrographs",
                leave=False,
            ):
                manifest_by_split[futures[fut]].extend(fut.result())

        for split_name, rows in manifest_by_split.items():
            if not rows:
                continue
            manifest_df = pd.DataFrame(rows)
            manifest_path = os.path.join(out_empiar_dir, f"manifest_{split_name}.csv")
            manifest_df.to_csv(manifest_path, index=False)
            print(f"Saved manifest to {manifest_path}")

if __name__ == "__main__":
    main()
