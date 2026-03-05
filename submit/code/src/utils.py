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


def generate_tiles(
    height: int, width: int, tile_size: int = 1024, overlap: int = 256
) -> Tuple[List[int], List[int]]:
    """Generate top-left coordinates for tiling with overlap and edge coverage."""

    step = max(1, tile_size - overlap)
    ys = list(range(0, max(1, height - tile_size + 1), step))
    xs = list(range(0, max(1, width - tile_size + 1), step))

    if ys[-1] + tile_size < height:
        ys.append(max(0, height - tile_size))
    if xs[-1] + tile_size < width:
        xs.append(max(0, width - tile_size))

    return ys, xs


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


def get_autocast_device_type(device) -> str | None:
    """Return a device_type string suitable for torch.amp.autocast or None if unsupported.

    Accepts a torch.device or string. Maps 'rocm' -> 'cuda', and allows 'cuda','xpu','cpu','hpu'.
    """
    try:
        # Accept either torch.device or string
        dev_type = device.type if hasattr(device, "type") else str(device)
    except Exception:
        dev_type = str(device)
    dev_type = str(dev_type).lower()
    if dev_type.startswith("rocm"):
        return "cuda"
    if dev_type in ("cuda", "cpu", "xpu", "hpu"):
        return dev_type
    return None


def make_gaussian_heatmap_local(
    coords: List[Tuple[float, float]],
    image_shape: Tuple[int, int],
    sigma: float,
    radius_factor: float = 3.0,
) -> np.ndarray:
    """Create a gaussian heatmap for given coordinates within a local tile."""

    h, w = image_shape
    heatmap = np.zeros((h, w), dtype=np.float32)
    if len(coords) == 0:
        return heatmap

    radius = int(radius_factor * sigma + 0.5)

    for x, y in coords:
        cx = int(round(x))
        cy = int(round(y))

        x0 = max(0, cx - radius)
        x1 = min(w, cx + radius + 1)
        y0 = max(0, cy - radius)
        y1 = min(h, cy + radius + 1)

        xs = np.arange(x0, x1) - cx
        ys = np.arange(y0, y1) - cy
        g = np.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) / (2 * sigma**2))
        if g.size == 0:
            continue
        if g.max() > 0:
            g /= g.max()
        heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], g)

    return heatmap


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
