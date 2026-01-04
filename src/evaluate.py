"""
Evaluation utilities: NMS, thresholding, and precision/recall/f1 metrics.
"""

from typing import List, Tuple
import os
import numpy as np
from scipy.ndimage import maximum_filter, label, center_of_mass
import torch
import argparse
from tqdm import tqdm
from contextlib import nullcontext
from sklearn.metrics import precision_recall_curve, auc
from .data_loader import TiledCryoDataset
from .models import get_model, available_models


def extract_peaks(
    prob_map: np.ndarray, min_distance, threshold
) -> List[Tuple[float, float]]:
    # prob_map is 2D array (H, W) with values in [0,1]
    if prob_map.ndim != 2:
        prob_map = prob_map.squeeze()
    # local maxima detection via maximum filter
    size = max(1, int(2 * min_distance + 1))
    local_max = prob_map == maximum_filter(prob_map, size=size)

    # Identify peaks above threshold
    detected_peaks = (prob_map >= threshold) & local_max

    # Handle plateaus by grouping connected components
    labeled, num_features = label(detected_peaks)

    coords = []
    if num_features > 0:
        # Use center of mass to get sub-pixel coordinates for each peak
        centers = center_of_mass(prob_map, labeled, range(1, num_features + 1))

        # Post-processing NMS to handle equal-value peaks that maximum_filter misses
        candidates = []
        for y, x in centers:
            # Get value at the integer coordinate
            val = prob_map[int(round(y)), int(round(x))]
            candidates.append({"x": float(x), "y": float(y), "val": val})

        # Sort by value descending
        candidates.sort(key=lambda c: c["val"], reverse=True)

        kept = []
        for c in candidates:
            is_close = False
            for k in kept:
                # Euclidean distance check
                dist = np.sqrt((c["x"] - k["x"]) ** 2 + (c["y"] - k["y"]) ** 2)
                if dist < min_distance:
                    is_close = True
                    break
            if not is_close:
                kept.append(c)

        coords = [(k["x"], k["y"]) for k in kept]

    return coords


def detect_particles(
    prob_map: np.ndarray,
    threshold: float,
    min_distance: int,
) -> List[Tuple[float, float]]:
    """Extract particle coordinates from a probability heatmap.

    This wraps `extract_peaks` and ensures squeezing and float conversion so callers in
    training/validation can reuse identical detection logic.
    """

    if prob_map.ndim != 2:
        prob_map = prob_map.squeeze()

    coords = extract_peaks(prob_map, min_distance=min_distance, threshold=threshold)
    return [(float(xp), float(yp)) for xp, yp in coords]


def calculate_metrics(
    pred_coords: List[Tuple[float, float]],
    true_coords: List[Tuple[float, float]],
    threshold_distance: float,
) -> Tuple[float, float, float]:
    pred = np.array(pred_coords) if len(pred_coords) > 0 else np.empty((0, 2))
    true = np.array(true_coords) if len(true_coords) > 0 else np.empty((0, 2))

    if len(pred) == 0:
        if len(true) == 0:
            return 1.0, 1.0, 1.0  # perfect
        else:
            return 0.0, 0.0, 0.0
    if len(true) == 0:
        return 0.0, 0.0, 0.0

    true_matched = np.zeros(len(true), dtype=bool)
    tp = 0
    for p in pred:
        # compute distances to all true points
        distances = np.sqrt(np.sum((true - p) ** 2, axis=1))
        # find nearest unmatched true within threshold
        idx = np.argmin(distances)
        if distances[idx] <= threshold_distance and not true_matched[idx]:
            tp += 1
            true_matched[idx] = True
    fp = len(pred) - tp
    fn = np.sum(~true_matched)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    return precision, recall, f1


def _resolve_min_distance(
    user_md: int | None, meta: dict | None, fallback: int = 90
) -> int:
    """Pick a reasonable min-distance: user override > box_size meta > fallback."""

    if user_md is not None:
        return int(user_md)
    if meta and "box_size" in meta:
        try:
            return int(round(float(meta["box_size"])))
        except Exception:
            pass
    return fallback


def evaluate_manifest(
    checkpoint: str,
    manifest_csv: str,
    out_dir: str | None = None,
    device: str = "cuda",
    threshold: float = 0.1,
    min_distance: int | None = None,
    max_samples: int | None = None,
    bf16: bool = False,
    model_name: str | None = None,
):
    """Evaluate on a tiled manifest (npz/npy) produced by preprocess.py."""

    device = torch.device(device)

    ckpt = torch.load(checkpoint, map_location=device)
    resolved_model = model_name or ckpt.get("model_name", "enhanced-unet")
    model_cfg = dict(ckpt.get("model_cfg") or {})
    # Ensure channel kwargs are present but do not double-pass if stored in checkpoint
    model_cfg.setdefault("in_channels", 1)
    model_cfg.setdefault("out_channels", 1)
    model = get_model(resolved_model, **model_cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    ds = TiledCryoDataset(manifest_csv)
    if max_samples:
        from torch.utils.data import Subset

        ds = Subset(ds, list(range(min(len(ds), max_samples))))

    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    if bf16:
        try:
            from .utils import get_autocast_device_type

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

    all_prec, all_rec, all_f1 = [], [], []
    all_scores, all_labels = [], []

    with torch.no_grad():
        for x, y, meta in tqdm(
            loader, desc=f"Eval {os.path.basename(manifest_csv)}", dynamic_ncols=True
        ):
            meta0 = meta[0] if isinstance(meta, list) and meta else meta
            md = _resolve_min_distance(min_distance, meta0, fallback=90)

            x = x.to(device, dtype=torch.float32)

            with autocast_ctx:
                out = torch.sigmoid(model(x))
                out = out.detach().cpu()
                if out.dtype in (torch.float16, torch.bfloat16):
                    out = out.float()
                out_np = out.squeeze().numpy()

            heat = y.to(torch.float32).squeeze().numpy()

            pcoords = detect_particles(out_np, threshold=threshold, min_distance=md)
            tcoords = detect_particles(heat, threshold=0.01, min_distance=1)

            p, r, f1 = calculate_metrics(pcoords, tcoords, threshold_distance=md)
            all_prec.append(p)
            all_rec.append(r)
            all_f1.append(f1)

            true_arr = np.array(tcoords) if len(tcoords) else np.empty((0, 2))
            matched = np.zeros(len(true_arr), dtype=bool)

            for px, py in pcoords:
                score = out_np[int(py), int(px)]
                label = 0
                if len(true_arr):
                    dists = np.sqrt(
                        np.sum((true_arr - np.array([px, py])) ** 2, axis=1)
                    )
                    idx = np.argmin(dists)
                    if dists[idx] <= md and not matched[idx]:
                        label = 1
                        matched[idx] = True

                all_scores.append(score)
                all_labels.append(label)

    mean_p = float(np.mean(all_prec)) if all_prec else 0.0
    mean_r = float(np.mean(all_rec)) if all_rec else 0.0
    mean_f1 = float(np.mean(all_f1)) if all_f1 else 0.0

    if len(set(all_labels)) > 1:
        prec_curve, rec_curve, _ = precision_recall_curve(all_labels, all_scores)
        auprc = auc(rec_curve, prec_curve)
    else:
        auprc = 0.0

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{os.path.basename(manifest_csv)}_result.txt")
        with open(out_path, "w") as f:
            f.write(f"manifest: {manifest_csv}\n")
            f.write(f"Precision: {mean_p:.4f}\n")
            f.write(f"Recall:    {mean_r:.4f}\n")
            f.write(f"F1:        {mean_f1:.4f}\n")
            f.write(f"AUPRC:     {auprc:.4f}\n")

        print(f"Saved → {out_path}")

    return mean_p, mean_r, mean_f1, auprc


def evaluate_manifests(
    checkpoint: str,
    data_root: str,
    out_dir: str,
    device: str = "cuda",
    threshold: float = 0.1,
    min_distance: int | None = None,
    max_samples: int | None = None,
    bf16: bool = False,
    model_name: str | None = None,
    manifest_pattern: str = "manifest_eval.csv",
):
    os.makedirs(out_dir, exist_ok=True)

    manifest_paths = []
    for root, _, files in os.walk(data_root):
        for fname in files:
            if fname == manifest_pattern:
                manifest_paths.append(os.path.join(root, fname))

    if len(manifest_paths) == 0:
        raise RuntimeError(
            f"No manifests matching '{manifest_pattern}' found under {data_root}"
        )

    results = {}
    for mp in sorted(manifest_paths):
        print(f"\n=== Evaluating manifest: {mp} ===")
        p, r, f1, auprc = evaluate_manifest(
            checkpoint=checkpoint,
            manifest_csv=mp,
            out_dir=None,
            device=device,
            threshold=threshold,
            min_distance=min_distance,
            max_samples=max_samples,
            bf16=bf16,
            model_name=model_name,
        )
        results[mp] = dict(precision=p, recall=r, f1=f1, auprc=auprc)

        out_path = os.path.join(
            out_dir, f"{os.path.basename(os.path.dirname(mp))}_result.txt"
        )
        with open(out_path, "w") as f:
            f.write(f"manifest: {mp}\n")
            f.write(f"Precision: {p:.4f}\n")
            f.write(f"Recall:    {r:.4f}\n")
            f.write(f"F1:        {f1:.4f}\n")
            f.write(f"AUPRC:     {auprc:.4f}\n")

        print(f"Saved → {out_path}")

    ps, rs, f1s, auprcs = [], [], [], []
    for v in results.values():
        ps.append(v["precision"])
        rs.append(v["recall"])
        f1s.append(v["f1"])
        auprcs.append(v["auprc"])

    summary = dict(
        precision=float(np.mean(ps)) if ps else 0.0,
        recall=float(np.mean(rs)) if rs else 0.0,
        f1=float(np.mean(f1s)) if f1s else 0.0,
        auprc=float(np.mean(auprcs)) if auprcs else 0.0,
    )

    overall_path = os.path.join(out_dir, "overall_results.txt")
    with open(overall_path, "w") as f:
        f.write("Overall evaluation (mean over manifests)\n")
        f.write(f"Precision: {summary['precision']:.4f}\n")
        f.write(f"Recall:    {summary['recall']:.4f}\n")
        f.write(f"F1-score:  {summary['f1']:.4f}\n")
        f.write(f"AUPRC:     {summary['auprc']:.4f}\n")

    print(f"Saved → {overall_path}")

    return results, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Root containing manifest_eval.csv files (will recurse).",
    )
    parser.add_argument("--out-dir", default="output/evaluate_results", type=str)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--min-distance", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--bf16",
        dest="bf16",
        action="store_true",
        default=True,
        help="Enable bfloat16 autocast during evaluation. Enabled by default; will attempt bfloat16 autocast on the selected device.",
    )
    parser.add_argument(
        "--no-bf16",
        dest="bf16",
        action="store_false",
        help="Disable bfloat16 autocast.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Model architecture to load. Defaults to checkpoint metadata (options: {', '.join(available_models())}).",
    )
    parser.add_argument(
        "--manifest-pattern",
        type=str,
        default="manifest_eval.csv",
        help="Filename of manifest to match under data-root.",
    )
    args = parser.parse_args()

    if args.model and args.model not in available_models():
        raise ValueError(
            f"Unknown model '{args.model}'. Choose from: {', '.join(available_models())}"
        )

    device = torch.device(args.device)

    print("Running tiled-manifest evaluation")
    results, summary = evaluate_manifests(
        checkpoint=args.checkpoint,
        data_root=args.data_root,
        out_dir=args.out_dir,
        device=args.device,
        threshold=args.threshold,
        min_distance=args.min_distance,
        max_samples=args.max_samples,
        bf16=args.bf16,
        model_name=args.model,
        manifest_pattern=args.manifest_pattern,
    )

    print(f"Precision: {summary['precision']:.4f}")
    print(f"Recall:    {summary['recall']:.4f}")
    print(f"F1-score:  {summary['f1']:.4f}")
    print(f"AUPRC:     {summary['auprc']:.4f}")
