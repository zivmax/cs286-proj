"""
Loading and preprocessing utilities for cryo-EM micrograph datasets.
"""

import os
import glob
import numpy as np
import mrcfile
from scipy.ndimage import gaussian_filter
from skimage.transform import resize
import pandas as pd
import starfile

from utils import load_mrc, find_mrc_list, parse_star_file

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
        image, (new_h, new_w), order=1, preserve_range=True, anti_aliasing=True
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

def preprocess_micrograph(image: np.ndarray, downsample_factor: int) -> np.ndarray:
    # Full preprocessing pipeline for a single micrograph
    # Downsample factor must be >=1

    img = image
    downsample_factor = max(1, downsample_factor)

    sigma = 6.0 / downsample_factor
    cutoff = 0.005 * downsample_factor
    low_pct = 1.5
    high_pct = 98.5

    # Crop to square
    img = crop_single_image(img, 2048)

    # Downsample is selectively applied due to its effect on image quality
    if downsample_factor > 1:
        img = downsample_image(img, downsample_factor)

    # Mock CTF correction via high-pass
    img = butterworth_highpass(img, cutoff_freq=cutoff, order=4)

    # Low-pass
    img = gaussian_lowpass(img, sigma=sigma)

    # Clip
    img = percent_clip(img, low_pct, high_pct)

    # Z-score
    # Keep it zero mean unit variance (z-score) to preserve training invariants
    img = zscore(img)

    return img

def preprocess_star(src_path: str, original_shape: tuple, out_dir: str = "processed_dataset"):
    """
    Process train.star and eval.star so that:
    - coordinates are updated after cropping the micrograph to 2048x2048
    - any particle whose coordinates fall outside the crop is removed
    """

    train_list = glob.glob(os.path.join(src_path, "**/*train*.star"), recursive=True)
    eval_list  = glob.glob(os.path.join(src_path, "**/*eval.star"), recursive=True)

    if len(train_list) == 0:
        raise RuntimeError("No *train.star found")
    if len(eval_list) == 0:
        raise RuntimeError("No *eval.star found")

    train_star_path = train_list[0]
    eval_star_path  = eval_list[0]

    print(train_star_path)

    train_df = parse_star_file(train_star_path)
    eval_df  = parse_star_file(eval_star_path)

    def find_xy_columns(df):
        x_col = y_col = None
        for c in df.columns:
            lc = c.lower()
            if "x" in lc and "coordinate" in lc:
                x_col = c
            if "y" in lc and "coordinate" in lc:
                y_col = c
        if x_col is None or y_col is None:
            raise RuntimeError(f"Cannot find _rlnCoordinateX/Y in star columns: {df.columns}")
        return x_col, y_col

    train_x, train_y = find_xy_columns(train_df)
    eval_x, eval_y   = find_xy_columns(eval_df)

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
    eval_new  = process_df(eval_df,  eval_x,  eval_y)

    os.makedirs(out_dir, exist_ok=True)

    new_train_star = os.path.join(out_dir, os.path.basename(train_star_path))
    new_eval_star  = os.path.join(out_dir, os.path.basename(eval_star_path))

    starfile.write({"particles": train_new}, new_train_star, overwrite=True)
    starfile.write({"particles": eval_new},  new_eval_star,  overwrite=True)

    print(f"original train: {train_df.shape}, new: {train_new.shape}")
    print(f"original eval: {eval_df.shape}, new: {eval_new.shape}")

    return

def preprocess_micrograph_no_resize(image: np.ndarray) -> np.ndarray:
    # Preprocessing with no downsampling or cropping for inference visualization.
    img = image

    sigma = 6.0
    cutoff = 0.005
    low_pct = 1.5
    high_pct = 98.5

    img = butterworth_highpass(img, cutoff_freq=cutoff, order=4)
    img = gaussian_lowpass(img, sigma=sigma)
    img = percent_clip(img, low_pct, high_pct)
    img = zscore(img)
    return img


def main(
    src_dir: str,
    downsample_factor: int = 1,
    out_dir: str = "Preprocessed_Dataset",
    seed: int = 0,
):
    import random

    random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    for empiar_id in os.listdir(src_dir):
        empiar_path = os.path.join(src_dir, empiar_id)
        if not os.path.isdir(empiar_path) or not empiar_id.startswith("empiar_"):
            continue
        
        image_dir = os.path.join(empiar_path, "micrograph")
        mrc_paths = find_mrc_list(image_dir)
        if len(mrc_paths) == 0:
            raise RuntimeError(f"No .mrc files found in {image_dir}")
        first_img = load_mrc(mrc_paths[0])
        original_shape = first_img.shape

        out_empiar_dir = os.path.join(out_dir, empiar_id)
        os.makedirs(out_empiar_dir, exist_ok=True)
        os.makedirs(os.path.join(out_empiar_dir, "micrograph"), exist_ok=True)

        try:
            preprocess_star(
                src_path=empiar_path,
                original_shape=original_shape,
                out_dir=os.path.join(out_empiar_dir)
            )
        except Exception as e:
            print(f"WARNING: preprocess_star failed for {empiar_id}: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sample and visualize preprocessed micrographs")
    parser.add_argument("--src-dir", required=True, help="Directory contain all files")
    parser.add_argument("--downsample", type=int, default=1, help="Downsample factor, -1 means no downsampling")
    parser.add_argument("--out-dir", default="preprocessed_dataset", help="Output directory to save visualizations")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampling")
    args = parser.parse_args()

    main(args.src_dir, downsample_factor=args.downsample, out_dir=args.out_dir, seed=args.seed)
    # print("Testing preprocess_star...")
    # mrc_paths = find_mrc_list(args.src_dir)
    # first_img = load_mrc(mrc_paths[0])
    # original_shape = first_img.shape
    # preprocess_star(
    #     src_path=args.src_dir,
    #     original_shape=original_shape,
    #     out_dir="test_processed_star"
    # )