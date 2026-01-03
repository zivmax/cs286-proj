import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from contextlib import nullcontext
from model import UNet
from data_loader import CryoCRABDataset
from evaluate import extract_peaks


def visualize(
    checkpoint: str,
    val_star: str,
    image_dir: str,
    downsample: int = 1,
    device: str = "cpu",
    output_path: str = "visualization.png",
    use_bf16: bool = False,
    show_pred: int = 0,
    inference: int = 1,
    sample_idx: int = 42
):
    """
    Visualize a micrograph, ground truth, and optionally model predictions.
    Note: Dataset is expected to be preprocessed externally (no runtime downsampling).
    """
    device = torch.device(device)
    if use_bf16 and device.type != "cuda":
        print("Warning: --bf16 specified but device is not CUDA; BF16 autocast disabled.")

    # Load dataset (single sample with particles). Keep box_size as visualization metadata.
    ds = CryoCRABDataset(val_star, image_dir)
    print(f"Dataset contains {len(ds)} micrographs.")
    # Use .item() on tensor comparisons to avoid boolean context errors
    # sample_idx = next(
    #     (i for i in range(len(ds)) if ds[i][1].max().item() > 0.5),
    #     0
    # )
    print(f"Visualizing sample index: {sample_idx}")
    x, y, meta = ds[sample_idx]
    x_np = x.squeeze().numpy()
    y_np = y.squeeze().numpy()

    # Initialize figure
    num_cols = 3 if show_pred else 2
    fig, axes = plt.subplots(1, num_cols, figsize=(5*num_cols + 1, 5))
    if num_cols == 1:
        axes = [axes]
    elif num_cols == 2:
        axes = list(axes)

    # Input micrograph
    axes[0].imshow(x_np, cmap="gray", origin="lower", interpolation="nearest")
    axes[0].set_title("Input Micrograph")
    axes[0].axis("off")

    import matplotlib.patches as patches

    # coordinates in dataset are stored in meta["dscoords"]
    coords = meta.get("dscoords", [])
    print(f"{len(coords)} coords found.")
    # radius displayed depends on visualization downsample parameter and dataset box_size
    box_size = meta["box_size"]
    radius = float(box_size) / max(1, downsample) / 2.0

    for (cx, cy) in coords:
        circ = patches.Circle(
            (cx, cy),
            radius=radius,
            linewidth=1.0,
            edgecolor="cyan",
            facecolor="none",
            alpha=0.8
        )
        axes[0].add_patch(circ)

    print(f"Radius of boxes in visualization: {radius} pixels (downsampled)")
    print(f"Image size:  x: {x_np.shape}, y: {y_np.shape}")

    # Ground truth heatmap
    axes[1].imshow(y_np, cmap="viridis", vmin=0, vmax=1, origin="lower", interpolation="nearest")
    if inference:
        axes[1].set_title("Predicted Heatmap")
    else:
        axes[1].set_title("Ground Truth Heatmap")
    axes[1].axis("off")
    true_peaks = extract_peaks(y_np, threshold=0.1, min_distance=1)
    if true_peaks:
        tx, ty = zip(*true_peaks)
        axes[1].scatter(tx, ty, c="red", s=10, marker="x")

    # Model prediction
    if show_pred:
        # Load model
        model = UNet(in_channels=1, out_channels=1)
        ckpt = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()

        x_in = x.unsqueeze(0).to(device)
        autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) \
            if use_bf16 and device.type == "cuda" else nullcontext()

        with torch.no_grad(), autocast_ctx:
            pred_logits = model(x_in)
            pred = torch.sigmoid(pred_logits).squeeze().cpu()
            if pred.dtype in (torch.bfloat16, torch.float16):
                pred = pred.to(torch.float32)
            pred_np = pred.numpy()

        print(f"Pred image size: {pred_np.shape}")
        axes[2].imshow(pred_np, cmap="viridis", vmin=0, vmax=1, origin="lower", interpolation="nearest")
        axes[2].set_title(f"Prediction (Max: {pred_np.max():.2f})")
        axes[2].axis("off")

        # Prediction min_distance uses dataset box_size and visualization downsample
        pred_min_dist = max(1, int((box_size / max(1, downsample)) / 2))
        pred_peaks = extract_peaks(pred_np, threshold=0.5, min_distance=pred_min_dist)
        if pred_peaks:
            px, py = zip(*pred_peaks)
            axes[2].scatter(px, py, c="red", s=10, marker="x")

        # Add colorbar
        fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=0, vmax=1)),
                     ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    plt.savefig(output_path)
    print(f"Saved visualization to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize Cryo-EM micrograph, GT, and optional predictions")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt", help="Path to trained UNet checkpoint")
    parser.add_argument("--val-star", type=str, help="Validation STAR file path")
    parser.add_argument("--image-dir", type=str, required=True, help="Directory containing all files")
    parser.add_argument("--downsample", type=int, default=1, help="Downsample factor (visualization only)")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use: 'cpu' or 'cuda'")
    parser.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast on CUDA")
    parser.add_argument("--output", type=str, default="visualization.png", help="Output image path")
    parser.add_argument("--pred", type=int, default=0, help="Compute and display prediction heatmap")
    parser.add_argument("--inference", type=int, default=0, help="Check the inference results.")
    args = parser.parse_args()

    print("Starting visualization...")

    visualize(
        checkpoint=args.checkpoint,
        val_star=args.val_star,
        image_dir=args.image_dir,
        downsample=args.downsample,
        device=args.device,
        output_path=args.output,
        use_bf16=args.bf16,
        show_pred=args.pred,
        inference = args.inference
    )