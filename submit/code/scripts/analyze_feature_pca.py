"""
Script for analyzing feature maps using PCA, specifically for Attention Gates.
"""

import argparse
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from contextlib import nullcontext

# Ensure project root is on path so `src` can be imported when running as a script.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.data_loader import TiledCryoDataset
from src.models import get_model
from src.models.unet_enhanced import AttentionGate


def _group_indices_by_micrograph(ds: TiledCryoDataset) -> dict[str, list[int]]:
    """Map micrograph_name -> list of dataset indices."""
    mg_to_indices: dict[str, list[int]] = {}
    for pos, _ in enumerate(ds.items):
        row = ds.df.iloc[pos]
        name = str(row["micrograph_name"])
        mg_to_indices.setdefault(name, []).append(pos)
    return mg_to_indices


def _flatten_for_pca(
    feature_map: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    max_points: int = 20000,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Return a (N, C) array sampled from a feature map for PCA.
    Accepts 3D (C, H, W) or 4D (B, C, H, W) with B=1.
    If mask is provided, also return (N,) array of labels (0 or 1).
    """
    fm = feature_map.detach().cpu().float()
    if fm.dim() == 4 and fm.shape[0] == 1:
        fm = fm.squeeze(0)
    if fm.dim() != 3:
        raise ValueError("Expected tensor of shape (C,H,W) or (1,C,H,W) for PCA flattening")

    c, h, w = fm.shape
    samples = fm.permute(1, 2, 0).reshape(-1, c)
    
    labels = None
    if mask is not None:
        # mask should be (1, H, W) or (H, W)
        m = mask.detach().cpu().float()
        if m.dim() == 4 and m.shape[0] == 1:
            m = m.squeeze(0)
        if m.dim() == 3:
            m = m.squeeze(0)
        if m.shape != (h, w):
            # best-effort resize if shapes disagree
            m = torch.nn.functional.interpolate(
                m.unsqueeze(0).unsqueeze(0), size=(h, w), mode="nearest"
            ).squeeze()
        labels = m.reshape(-1).numpy()
        labels = (labels > 0.5).astype(int)

    total = samples.shape[0]
    if total > max_points:
        idx = np.random.choice(total, max_points, replace=False)
        samples = samples[idx]
        if labels is not None:
            labels = labels[idx]
            
    return samples.numpy(), labels


def _pca_2d(data: np.ndarray) -> np.ndarray:
    """Compute first two principal components using SVD."""
    data = data - data.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(data, full_matrices=False)
    components = vt[:2].T
    return data @ components


def _plot_attention_pca(
    flattened_triplets: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    output_path: str,
):
    """
    Plot PCA overlays for each attention gate (before vs after).
    Color-code by ground truth labels if available.
    """
    if not flattened_triplets:
        print("No attention gates found; skipping PCA plot.")
        return

    num_layers = len(flattened_triplets)
    # Create 2 subplots per layer: Before and After
    fig, axes = plt.subplots(2, num_layers, figsize=(5 * num_layers, 10))
    
    # Handle single layer case where axes is 1D or scalar
    if num_layers == 1:
        axes = np.array([axes]).T # Make it (2, 1)
    elif axes.ndim == 1:
        # If 1 row (unlikely with 2 rows requested), reshape
        pass

    # axes shape: (2, num_layers)
    
    for idx, (before, after, labels) in enumerate(flattened_triplets):
        combo = np.concatenate([before, after], axis=0)
        coords = _pca_2d(combo)
        before_coords = coords[: before.shape[0]]
        after_coords = coords[before.shape[0] :]

        # Define colors
        # If labels exist: 0 -> Background (Blue/Gray), 1 -> Particle (Red)
        # If no labels: Blue for Before, Orange for After (old style) - but here we split plots
        
        if labels is not None:
            # Background indices
            bg_idx = labels == 0
            fg_idx = labels == 1
            
            # Plot Before
            ax_before = axes[0, idx]
            ax_before.scatter(
                before_coords[bg_idx, 0], before_coords[bg_idx, 1],
                s=4, alpha=0.2, c='lightgray', label='Background'
            )
            ax_before.scatter(
                before_coords[fg_idx, 0], before_coords[fg_idx, 1],
                s=6, alpha=0.6, c='red', label='Particle'
            )
            ax_before.set_title(f"Gate {idx + 1} - Before")
            ax_before.set_xlabel("PC1")
            ax_before.set_ylabel("PC2")
            ax_before.grid(True, alpha=0.2)
            if idx == 0: ax_before.legend()

            # Plot After
            ax_after = axes[1, idx]
            ax_after.scatter(
                after_coords[bg_idx, 0], after_coords[bg_idx, 1],
                s=4, alpha=0.2, c='lightgray', label='Background'
            )
            ax_after.scatter(
                after_coords[fg_idx, 0], after_coords[fg_idx, 1],
                s=6, alpha=0.6, c='red', label='Particle'
            )
            ax_after.set_title(f"Gate {idx + 1} - After")
            ax_after.set_xlabel("PC1")
            ax_after.set_ylabel("PC2")
            ax_after.grid(True, alpha=0.2)
            
        else:
            # Fallback to old style if no labels (shouldn't happen with this script logic)
            ax = axes[0, idx]
            ax.scatter(before_coords[:, 0], before_coords[:, 1], s=6, alpha=0.35, c="#1f77b4")
            ax.set_title(f"Gate {idx + 1} - Before")
            
            ax = axes[1, idx]
            ax.scatter(after_coords[:, 0], after_coords[:, 1], s=6, alpha=0.35, c="#ff7f0e")
            ax.set_title(f"Gate {idx + 1} - After")

    fig.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close(fig)
    print(f"Saved attention PCA plot to {output_path}")


def attention_pca(
    checkpoint: str,
    tile_manifest: str,
    device: str = "cpu",
    sample_idx: int = 0,
    use_bf16: bool = False,
    model_name: str | None = None,
    max_points: int = 20000,
    output_path: str = "attention_pca.png",
):
    """Run a forward pass, capture attention gate features, and plot PCA overlays."""
    device = torch.device(device)

    ds = TiledCryoDataset(tile_manifest)
    if sample_idx >= len(ds):
        raise IndexError(
            f"sample_idx={sample_idx} out of range for dataset size {len(ds)}"
        )

    mg_map = _group_indices_by_micrograph(ds)
    target_row = ds.df.iloc[sample_idx]
    target_name = str(target_row["micrograph_name"])
    tile_indices = mg_map[target_name]

    ckpt = torch.load(checkpoint, map_location=device)
    resolved_model = model_name or ckpt.get("model_name", "enhanced-unet")

    # Prefer checkpoint-stored architecture hyperparameters to avoid width/depth mismatches.
    model_cfg = ckpt.get("model_cfg", {}) or {}
    model_kwargs = {
        "in_channels": model_cfg.get("in_channels", 1),
        "out_channels": model_cfg.get("out_channels", 1),
        "features": model_cfg.get("features"),
        "bottleneck_channels": model_cfg.get("bottleneck_channels"),
        "dropout": model_cfg.get("dropout", 0.1),
    }

    model = get_model(resolved_model, **model_kwargs)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    gates = [m for m in model.modules() if isinstance(m, AttentionGate)]
    # Store list of (skip, output) tuples for each gate
    # We will process them immediately after each forward pass to associate with mask
    attn_store: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [list() for _ in gates]
    handles = []

    def _make_hook(g_idx: int):
        def _attn_hook(module: AttentionGate, inputs, output):
            skip = inputs[0]
            # Capture only the latest pass
            attn_store[g_idx].append((skip.detach().cpu(), output.detach().cpu()))
        return _attn_hook

    for i, mod in enumerate(gates):
        handles.append(mod.register_forward_hook(_make_hook(i)))

    if use_bf16:
        try:
            from src.utils import get_autocast_device_type

            dev_type = get_autocast_device_type(device)
            if dev_type is None:
                raise RuntimeError("Unsupported device for BF16 autocast")
            autocast_ctx = torch.amp.autocast(
                device_type=dev_type, dtype=torch.bfloat16
            )
        except Exception:
            print(
                f"Warning: BF16 autocast requested but not supported on device {device}; disabling autocast."
            )
            autocast_ctx = nullcontext()
    else:
        autocast_ctx = nullcontext()

    # Store flattened results: list of (before_all, after_all, labels_all) for each gate
    # We'll accumulate them in lists first
    gate_samples = [ {"before": [], "after": [], "labels": []} for _ in gates ]

    with torch.no_grad(), autocast_ctx:
        for idx in tile_indices:
            # Clear previous captures
            for g_list in attn_store:
                g_list.clear()
                
            x_tile, y_tile, _ = ds[idx]
            x_in = x_tile.unsqueeze(0).to(device=device, dtype=torch.float32)
            
            # Forward pass
            _ = model(x_in)
            
            # Process captured features for this tile
            # y_tile is (1, H_orig, W_orig)
            y_mask = y_tile.float().unsqueeze(0) # (1, 1, H, W)
            
            for g_idx, g_list in enumerate(attn_store):
                if not g_list:
                    continue
                
                # There should be exactly one capture per tile (batch size 1)
                skip, out = g_list[0] 
                # skip: (1, C, H_feat, W_feat)
                
                _, _, h_feat, w_feat = skip.shape
                
                # Resize mask to match feature map size
                # Use nearest neighbor for mask to keep it binary-ish, or bilinear and threshold
                resized_mask = F.interpolate(
                    y_mask, size=(h_feat, w_feat), mode='nearest'
                ).squeeze(0) # (1, H_feat, W_feat)
                
                # Flatten and sample
                # We use a smaller max_points per tile to avoid memory explosion, 
                # or we can sample later. Let's sample per tile.
                # But we want global PCA. 
                # Strategy: Collect all pixels (or a large subset) then PCA?
                # Or sample per tile. Let's sample per tile to keep it manageable.
                
                b_samp, l_samp = _flatten_for_pca(skip, resized_mask, max_points=max_points // len(tile_indices) + 100)
                a_samp, _ = _flatten_for_pca(out, resized_mask, max_points=max_points // len(tile_indices) + 100)
                
                # Note: _flatten_for_pca randomizes indices. 
                # If we call it twice, we get different indices for before and after!
                # We must ensure we sample the SAME indices for before and after to compare them point-to-point?
                # Actually, for distribution comparison (PCA), it doesn't strictly matter if they are the exact same pixels,
                # as long as they are from the same distribution.
                # BUT, for "Before vs After" shift visualization, it's better if they are paired?
                # The current _plot_attention_pca plots them as separate scatter clouds.
                # However, if we want to see "where did THIS particle pixel go?", paired is better.
                # Let's fix _flatten_for_pca to return indices or handle both.
                
                # Refined approach: Flatten both, then sample indices, then extract.
                
                # Flatten manually here to ensure sync
                c = skip.shape[1]
                skip_flat = skip.float().permute(0, 2, 3, 1).reshape(-1, c).numpy()
                out_flat = out.float().permute(0, 2, 3, 1).reshape(-1, c).numpy()
                mask_flat = resized_mask.permute(1, 2, 0).reshape(-1).numpy()
                
                total_pixels = skip_flat.shape[0]
                n_samples = min(total_pixels, max_points // len(tile_indices) + 100)
                
                indices = np.random.choice(total_pixels, n_samples, replace=False)
                
                gate_samples[g_idx]["before"].append(skip_flat[indices])
                gate_samples[g_idx]["after"].append(out_flat[indices])
                gate_samples[g_idx]["labels"].append(mask_flat[indices])

    for h in handles:
        h.remove()

    # Aggregate and Plot
    flattened_triplets = []
    for g_data in gate_samples:
        if not g_data["before"]:
            continue
            
        before_all = np.concatenate(g_data["before"], axis=0)
        after_all = np.concatenate(g_data["after"], axis=0)
        labels_all = np.concatenate(g_data["labels"], axis=0)
        
        # Global downsample if still too large
        if before_all.shape[0] > max_points:
            idx = np.random.choice(before_all.shape[0], max_points, replace=False)
            before_all = before_all[idx]
            after_all = after_all[idx]
            labels_all = labels_all[idx]
            
        flattened_triplets.append((before_all, after_all, labels_all))

    _plot_attention_pca(flattened_triplets, output_path=output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze feature maps using PCA")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--tile-manifest", required=True, help="CSV manifest for tiled micrographs")
    parser.add_argument("--sample-idx", type=int, default=0, help="Sample index to analyze")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", type=str, default=None, help="Model architecture override")
    parser.add_argument("--output", type=str, default="attention_pca.png", help="Output plot path")
    parser.add_argument("--max-points", type=int, default=20000, help="Max points for PCA")
    parser.add_argument("--bf16", action="store_true", default=True, help="Enable bfloat16")
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")

    args = parser.parse_args()

    attention_pca(
        checkpoint=args.checkpoint,
        tile_manifest=args.tile_manifest,
        device=args.device,
        sample_idx=args.sample_idx,
        use_bf16=args.bf16,
        model_name=args.model,
        max_points=args.max_points,
        output_path=args.output,
    )