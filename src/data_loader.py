"""
Data loading utilities for Cryo-EM dataset. Implements star parsing, micrograph scanning, and CryoEMDataset.
"""

from typing import List, Dict, Tuple
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from utils import load_mrc, find_mrc_mapping, parse_star_file, read_boxsize_csv


def micrograph_to_coords_from_star(
    star_df: pd.DataFrame,
) -> Dict[str, List[Tuple[float, float]]]:
    """
    Build mapping:
        micrograph_basename -> list of (x, y)
    """

    def find_col(df, names):
        for n in names:
            if n in df.columns:
                return n
        lower = {c.lower(): c for c in df.columns}
        for n in names:
            if n.lower() in lower:
                return lower[n.lower()]
        return None

    micro_col = find_col(star_df, ["rlnMicrographName"])
    x_col = find_col(star_df, ["rlnCoordinateX"])
    y_col = find_col(star_df, ["rlnCoordinateY"])

    # print(micro_col, x_col, y_col)

    if None in (micro_col, x_col, y_col):
        raise ValueError("STAR file missing required columns")

    mg_to_coords: Dict[str, List[Tuple[float, float]]] = {}

    for _, r in star_df.iterrows():
        mg_name = os.path.basename(str(r[micro_col]))
        coords = mg_to_coords.setdefault(mg_name, [])
        coords.append((float(r[x_col]), float(r[y_col])))

    # print(mg_to_coords)
    return mg_to_coords

def make_gaussian_heatmap_local(
    coords: List[Tuple[float, float]],
    image_shape: Tuple[int, int],
    sigma: float,
    radius_factor: float = 3.0,
) -> np.ndarray:

    h, w = image_shape
    heatmap = np.zeros((h, w), dtype=np.float32)
    if len(coords) == 0:
        return heatmap

    radius = int(radius_factor * sigma + 0.5)

    for x, y in coords:
        cx = int(round(x))
        cy = int(round(y))

        # Local window bounds (clipped to image)
        x0 = max(0, cx - radius)
        x1 = min(w, cx + radius + 1)
        y0 = max(0, cy - radius)
        y1 = min(h, cy + radius + 1)

        # print(cx, cy, x0, x1, y0, y1, radius)

        # Generate local gaussian
        xs = np.arange(x0, x1) - cx
        ys = np.arange(y0, y1) - cy
        g = np.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) / (2 * sigma ** 2))
        if g.size == 0:
            print("G size = 0?")
            # continue
        if g.max() > 0:
            g /= g.max()
        heatmap[y0:y1, x0:x1] = np.maximum(
            heatmap[y0:y1, x0:x1], g
        )
    # heatmap = np.clip(heatmap, 0.0, 1.0)
    return heatmap


class CryoCRABDataset(Dataset):
    """
    Load preprocessed micrographs and their particle coordinates from a STAR file.

    Assumes:
    - Images already preprocessed and in the `image_dir`; no on-the-fly preprocessing.
    - STAR file contains `_rlnMicrographName`, `_rlnCoordinateX`, `_rlnCoordinateY`.
    """

    def __init__(
        self,
        star_file_path: str,
        image_dir: str,
        boxsize_csv: str | None = None,
        default_box_size: float = 128.0,
    ):
        self.star_file_path = star_file_path
        self.image_dir = image_dir
        self.default_box_size = float(default_box_size)

        self.boxsize_map = (
            read_boxsize_csv(boxsize_csv) if boxsize_csv else {}
        )

        self.image_map = find_mrc_mapping(self.image_dir)
        self.star_df = parse_star_file(self.star_file_path)
        self.mg_to_coords = micrograph_to_coords_from_star(self.star_df)
        self.items = sorted(list(self.mg_to_coords.keys()))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_name = self.items[idx]
        img_path = os.path.join(self.image_dir, "micrograph", img_name)
        # img_path = os.path.join(self.image_dir, img_name)
        img = load_mrc(img_path)

        # print(img_name)
        # print(img.shape)

        coords = self.mg_to_coords.get(img_name, [])
        # print(coords)
        # Because there is no downsampling at runtime, ds_coords equals raw coords.
        ds_coords = [(float(x), float(y)) for (x, y) in coords]

        parts = os.path.splitext(img_name)[0].split("_")
        dataset_name = "_".join(parts[1:3]) if len(parts) >= 3 else parts[0]
        dataset_key = dataset_name.replace("_", "-")
        box_size = float(self.boxsize_map.get(dataset_key, self.default_box_size))

        h, w = img.shape
        sigma = max(1.0, (box_size) / 6.0)
        heat = make_gaussian_heatmap_local(ds_coords, (h, w), sigma)

        x = torch.from_numpy(img.astype(np.float32)).unsqueeze(0)
        y = torch.from_numpy(heat.astype(np.float32)).unsqueeze(0)
        meta = {
            "dscoords": ds_coords,
            "box_size": box_size
        }
        return x, y, meta


if __name__ == "__main__":
    print("Data loader module loaded")