"""
Loading and preprocessing utilities for cryo-EM micrograph datasets.
"""
import os
import glob
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
import starfile
import mrcfile

def load_mrc(path: str) -> np.ndarray:
    # Load an MRC file and return as a numpy array
    with mrcfile.open(path, permissive=True) as mrc:
        data = mrc.data.astype(np.float32)
    return data

def find_mrc_mapping(root_dir: str, pattern: str = "**/*.mrc") -> Dict[str, str]:
    # Returns mapping from filename to full path
    matches = glob.glob(os.path.join(root_dir, pattern), recursive=True)
    mapping = {os.path.basename(p): p for p in matches}
    return mapping


def find_mrc_list(image_dir: str, pattern: str = "**/*.mrc"):
    # Returns list of all mrc file paths in the directory
    pattern_path = os.path.join(image_dir, pattern)
    return glob.glob(pattern_path, recursive=True)

def get_dataset_name(train_star: str) -> str:
    return (
        os.path.basename(os.path.dirname(train_star))
        if os.path.exists(train_star)
        else "unknown"
    )

def read_boxsize_csv(csv_path: str) -> Dict[str, float]:
    df = pd.read_csv(csv_path)
    # Assume columns: dataset_id, box_size
    mapping = {}
    if "dataset_id" in df.columns and "box_size" in df.columns:
        for _, r in df.iterrows():
            mapping[str(r["dataset_id"])] = float(r["box_size"])
    elif df.shape[1] >= 2:
        # fallback to first two columns
        for _, r in df.iterrows():
            mapping[str(r.iloc[0])] = float(r.iloc[1])
    return mapping

def find_box_size(csv_path: str, dataset_name: str) -> float:
    # Find box size for given dataset_id from CSV file
    df = pd.read_csv(csv_path)
    # df["dataset_name"] = df["dataset_name"].astype(str)
    # dataset_name = str(dataset_name)

    if "box_size" not in df.columns:
        raise ValueError("CSV missing 'box_size' column")

    box_map = df.set_index("dataset_name")["box_size"].to_dict()
    dataset_name = dataset_name.replace("_", "-")
    return float(box_map.get(dataset_name, 128.0))

def parse_star_file(star_path: str) -> pd.DataFrame:
    try:
        star = starfile.read(star_path)
    except Exception:
        # fallback to pandas reading if starfile not available
        return pd.read_csv(star_path, sep=r"\s+", comment="#", header=None)

    if isinstance(star, dict):
        if "particles" in star:
            return star["particles"]
        first_key = next(iter(star))
        return star[first_key]
    if isinstance(star, pd.DataFrame):
        return star

    raise ValueError(f"Unsupported STAR structure in {star_path}: {type(star)}")

def _to_uint8(img: np.ndarray) -> np.ndarray:
    # normalize to 0-255 for PNG saving
    mn = np.nanmin(img)
    mx = np.nanmax(img)
    if np.isfinite(mn) and np.isfinite(mx) and mx > mn:
        scaled = (img - mn) / (mx - mn)
    else:
        scaled = img - mn
    scaled = np.clip(scaled, 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)

if __name__ == "__main__":
    print("Testing find_mrc_list...")
    mrcs = find_mrc_list("CS286_Project_Dataset/empiar_10216/")
    print(f"Found {len(mrcs)} MRC files.")

    # print("Testing get_dataset_id_str...")
    # str = get_dataset_name("CS286_Project_Dataset/empiar_10216/empiar_10216_particles_train_v6_micrograph_curated.star")
    # print(str)

    # print("Testing find_box_size...")
    # box_size = find_box_size("CS286_Project_Dataset/boxsize.csv", str)
    # print(f"Box size for dataset {str}: {box_size}")