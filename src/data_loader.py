"""
Data loading utilities for Cryo-EM dataset. Implements star parsing, micrograph scanning, and CryoEMDataset.
"""

from typing import List, Dict, Tuple, Sequence
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .utils import (
    load_mrc,
    find_mrc_mapping,
    parse_star_file,
    read_boxsize_csv,
    make_gaussian_heatmap_local,
)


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

        self.boxsize_map = read_boxsize_csv(boxsize_csv) if boxsize_csv else {}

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
        meta = {"dscoords": ds_coords, "box_size": box_size}
        return x, y, meta


class TiledCryoDataset(Dataset):
    """Dataset for pre-tiled micrographs produced by preprocess.py."""

    @staticmethod
    def _normalize_path_series(series: pd.Series) -> pd.Series:
        """Convert Windows-style separators to POSIX and collapse redundant parts."""
        return (
            series.astype(str).str.replace("\\", "/", regex=False).map(os.path.normpath)
        )

    required_cols_npz = {
        "npz_path",
        "micrograph_name",
        "dataset_id",
        "y0",
        "x0",
        "height",
        "width",
        "box_size",
    }

    required_cols_npy = {
        "tile_path",
        "heatmap_path",
        "micrograph_name",
        "dataset_id",
        "y0",
        "x0",
        "height",
        "width",
        "box_size",
    }

    def __init__(self, manifest_csv: str | Sequence[str], cache_ratio: float = 0.0):
        """
        Load one or many manifest CSVs and concatenate them in-memory.
        cache_ratio: Fraction of dataset to cache in RAM (0.0 to 1.0).
        """

        manifest_list = (
            [manifest_csv] if isinstance(manifest_csv, str) else list(manifest_csv)
        )
        if len(manifest_list) == 0:
            raise ValueError("At least one manifest CSV is required")

        dfs: list[pd.DataFrame] = []
        detected_format: str | None = None

        for path in manifest_list:
            df = pd.read_csv(path)
            cols = set(df.columns)

            if self.required_cols_npz <= cols:
                fmt = "npz"
                df["npz_path"] = self._normalize_path_series(df["npz_path"])
            elif self.required_cols_npy <= cols:
                fmt = "npy"
                df["tile_path"] = self._normalize_path_series(df["tile_path"])
                df["heatmap_path"] = self._normalize_path_series(df["heatmap_path"])
            else:
                raise ValueError(
                    "Manifest missing required columns for npz or npy formats; "
                    f"found {cols} in {path}"
                )

            if detected_format is None:
                detected_format = fmt
            elif detected_format != fmt:
                raise ValueError(
                    "All manifests must share the same format (npz or npy); "
                    f"got {detected_format} and {fmt}"
                )

            dfs.append(df)

        self.format = detected_format or "npz"
        self.manifest_path = (
            manifest_list if len(manifest_list) > 1 else manifest_list[0]
        )
        self.df = pd.concat(dfs, ignore_index=True)
        self.items = list(self.df.index)

        # Caching logic
        self.cache = {}
        if cache_ratio > 0:
            num_to_cache = int(len(self.items) * cache_ratio)
            print(
                f"Caching {num_to_cache} / {len(self.items)} items ({cache_ratio:.1%})..."
            )

            # Randomly select indices to cache to avoid bias
            indices_to_cache = np.random.choice(self.items, num_to_cache, replace=False)

            from tqdm import tqdm

            for idx in tqdm(
                indices_to_cache, desc="Caching dataset", dynamic_ncols=True
            ):
                self.cache[idx] = self._load_raw_data(idx)

    def _load_raw_data(self, idx):
        row = self.df.iloc[idx]
        if self.format == "npz":
            npz_path = os.path.normpath(str(row["npz_path"]).replace("\\", "/"))
            with np.load(npz_path) as data:
                tile = data["image"]  # expect float16 on disk
                heatmap = data["heatmap"]
        else:
            tile_path = os.path.normpath(str(row["tile_path"]).replace("\\", "/"))
            heatmap_path = os.path.normpath(str(row["heatmap_path"]).replace("\\", "/"))
            tile = np.load(tile_path)
            heatmap = np.load(heatmap_path)
        return tile, heatmap

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if idx in self.cache:
            tile, heatmap = self.cache[idx]
        else:
            tile, heatmap = self._load_raw_data(idx)

        x = torch.from_numpy(tile).unsqueeze(0).to(torch.bfloat16)
        y = torch.from_numpy(heatmap).unsqueeze(0).to(torch.bfloat16)

        meta = {
            "micrograph_name": row["micrograph_name"],
            "dataset_id": row["dataset_id"],
            "y0": float(row["y0"]),
            "x0": float(row["x0"]),
            "height": int(row["height"]),
            "width": int(row["width"]),
            "box_size": float(row["box_size"]),
        }

        optional = [
            "micrograph_height",
            "micrograph_width",
            "tile_size",
            "overlap",
            "trim_top",
            "trim_bottom",
            "trim_left",
            "trim_right",
            "valid_height",
            "valid_width",
        ]

        for key in optional:
            if key in row:
                meta[key] = row[key]

        return x, y, meta


if __name__ == "__main__":
    print("Data loader module loaded")
