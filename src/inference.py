"""
Inference script for Cryo-EM particle picking.

- Load preprocessed micrographs
- Downsample by factor 2
- Tile into overlapping 1024x1024 patches
- Run U-Net inference
- Stitch probability maps
- Extract particle coordinates
- Write STAR file with coordinates scaled back to original space
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from contextlib import nullcontext
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import starfile
import pandas as pd

from model import UNet
from utils import load_mrc, find_mrc_list, read_boxsize_csv
from preprocess import preprocess_micrograph_no_resize
from data_loader import CryoCRABDataset
from evaluate import extract_peaks

def generate_tiles(h, w, tile_size=1024, overlap=256):
    step = tile_size - overlap
    ys = list(range(0, max(1, h - tile_size + 1), step))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if ys[-1] + tile_size < h:
        ys.append(h - tile_size)
    if xs[-1] + tile_size < w:
        xs.append(w - tile_size)
    return ys, xs


def stitch_tiles(accum, weight, patch, y, x):
    h, w = patch.shape
    accum[y:y+h, x:x+w] += patch
    weight[y:y+h, x:x+w] += 1.0

def visualize_inference(
    checkpoint: str,
    infer_star: str,
    image_dir: str,
    device: str = "cuda",
    tile_size: int = 1024,
    box_size: float = 128.0,
    threshold: float = 0.5,
    output_path: str = "inference_visualization.png",
    use_bf16: bool = False,
):
    """
    Visualize inference results for a fixed sample_idx = 42.

    Outputs 4 panels:
    1. Raw micrograph
    2. Preprocessed (no resize) micrograph + tile grid
    3. Predicted heatmap (full image)
    4. Raw micrograph + predicted particle circles
    """

    device = torch.device(device)
    if use_bf16 and device.type != "cuda":
        print("Warning: bf16 requested but CUDA not available.")

    ds = CryoCRABDataset(infer_star, image_dir)
    print(f"Inference dataset size: {len(ds)}")

    sample_idx = 42
    if sample_idx >= len(ds):
        raise IndexError(f"sample_idx={sample_idx} out of range")

    x_dummy, _, meta = ds[sample_idx]
    micrograph_name = ds.items[sample_idx]
    mrc_path = ds.image_map[micrograph_name]

    raw = load_mrc(mrc_path)
    H, W = raw.shape

    ckpt = torch.load(checkpoint, map_location=device)
    model = UNet(in_channels=1, out_channels=1)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16 and device.type == "cuda"
        else nullcontext()
    )

    full_heatmap = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad(), autocast_ctx:
        for y0 in range(0, H, tile_size):
            for x0 in range(0, W, tile_size):
                y1 = min(y0 + tile_size, H)
                x1 = min(x0 + tile_size, W)

                tile = raw[y0:y1, x0:x1]
                tile_proc = preprocess_micrograph_no_resize(tile)
                tile_tensor = (
                    torch.from_numpy(tile_proc)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .float()
                    .to(device)
                )

                pred_logits = model(tile_tensor)
                pred = torch.sigmoid(pred_logits).squeeze().cpu().float().numpy()

                full_heatmap[y0:y1, x0:x1] += pred
                count_map[y0:y1, x0:x1] += 1.0

    full_heatmap /= np.maximum(count_map, 1.0)

    min_distance = int(box_size / 2)
    pred_coords = extract_peaks(
        full_heatmap, min_distance=min_distance, threshold=threshold
    )

    print(f"Predicted particles: {len(pred_coords)}")

    processed_full = preprocess_micrograph_no_resize(raw)
    fig, axes = plt.subplots(1, 4, figsize=(22, 6))

    # 1. Raw
    axes[0].imshow(raw, cmap="gray", origin="lower")
    axes[0].set_title("Raw Micrograph")
    axes[0].axis("off")

    # 2. Processed + tiles
    axes[1].imshow(processed_full, cmap="gray", origin="lower")
    axes[1].set_title("Processed (no resize) + tiles")
    axes[1].axis("off")

    for y in range(0, H, tile_size):
        for x in range(0, W, tile_size):
            rect = patches.Rectangle(
                (x, y),
                min(tile_size, W - x),
                min(tile_size, H - y),
                linewidth=0.6,
                edgecolor="yellow",
                facecolor="none",
                alpha=0.5,
            )
            axes[1].add_patch(rect)

    # 3. Heatmap
    im = axes[2].imshow(
        full_heatmap, cmap="viridis", vmin=0, vmax=1, origin="lower"
    )
    axes[2].set_title("Predicted Heatmap")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    # 4. Raw + predictions
    axes[3].imshow(raw, cmap="gray", origin="lower")
    axes[3].set_title("Predicted Particles")
    axes[3].axis("off")

    radius = box_size / 2.0
    for (px, py) in pred_coords:
        circ = patches.Circle(
            (px, py),
            radius=radius,
            edgecolor="red",
            facecolor="none",
            linewidth=1.0,
            alpha=0.8,
        )
        axes[3].add_patch(circ)

    fig.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"[Inference visualization saved] {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, help="Target dataset directory")
    parser.add_argument("--output-star", default="output/pred_result.star", help="Output STAR file")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--boxsize-csv", default="autodl-tmp/boxsize.csv")
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--visualize", action="store_false")
    args = parser.parse_args()

    # visualize_inference(checkpoint=args.checkpoint,
    #                     infer_star="output/pred_result_10028.star",
    #                     image_dir=args.input_dir,)

    out_dir = os.path.dirname(args.output_star)
    if out_dir != "":
        os.makedirs(out_dir, exist_ok=True)

    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = UNet(in_channels=1, out_channels=1)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    if args.bf16 and device.type == "cuda":
        autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        autocast_ctx = nullcontext()

    try:
        box_map = read_boxsize_csv(args.boxsize_csv) if args.boxsize_csv else {}
    except FileNotFoundError:
        print(f"Warning: boxsize CSV not found at {args.boxsize_csv}; falling back to defaults.")
        box_map = {}
    micrograph_dir = os.path.join(args.input_dir, "micrograph")
    mrc_list = find_mrc_list(micrograph_dir)

    all_rows = []

    for mrc_path in tqdm(mrc_list, desc="Inference"):
        img_name = os.path.basename(mrc_path)
        img = load_mrc(mrc_path)

        img_ds = img[::2, ::2]
        h, w = img_ds.shape
        # h, w = img.shape

        prob_accum = np.zeros((h, w), dtype=np.float32)
        prob_weight = np.zeros((h, w), dtype=np.float32)

        ys, xs = generate_tiles(h, w, args.tile_size, args.overlap)

        with torch.no_grad():
            for y in ys:
                for x in xs:
                    original_patch = img_ds[y:y+args.tile_size, x:x+args.tile_size]
                    # original_patch = img[y:y+args.tile_size, x:x+args.tile_size]
                    patch = preprocess_micrograph_no_resize(original_patch)

                    # Pad if needed
                    ph, pw = patch.shape
                    if ph < args.tile_size or pw < args.tile_size:
                        pad_h = args.tile_size - ph
                        pad_w = args.tile_size - pw
                        patch = np.pad(
                            patch,
                            ((0, pad_h), (0, pad_w)),
                            mode="reflect"
                        )

                    inp = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)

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
        min_dist = max(1, int((box_size / 2) / 2))  # box/2 then downsample

        peaks = extract_peaks(prob_map, min_distance=min_dist, threshold=args.threshold)
        for x_ds, y_ds in peaks:
            all_rows.append(
                {
                    "rlnMicrographName": img_name,
                    "rlnCoordinateX": float(x_ds * 2),
                    "rlnCoordinateY": float(y_ds * 2),
                    "rlnAutopickFigureOfMerit": float(prob_map[int(y_ds), int(x_ds)]),
                    "rlnImageSize": 128
                }
            )

    df = pd.DataFrame(all_rows)
    starfile.write({"particles": df}, args.output_star, overwrite=True)
    print(f"Saved inference results to {args.output_star}")

    # if args.visualize:
    #     visualize_inference(checkpoint=args.checkpoint,
    #                         infer_star=args.output_star,
    #                         image_dir=args.input_dir)
