"""
Evaluation utilities: NMS, thresholding, and precision/recall/f1 metrics.
"""

from typing import List, Tuple
import os
import numpy as np
from scipy.ndimage import maximum_filter
import torch
import argparse
from model import UNet
from data_loader import CryoCRABDataset
from tqdm import tqdm
from contextlib import nullcontext
from sklearn.metrics import precision_recall_curve, auc
from utils import find_mrc_list

def extract_peaks(
    prob_map: np.ndarray, min_distance, threshold
) -> List[Tuple[float, float]]:
    # prob_map is 2D array (H, W) with values in [0,1]
    if prob_map.ndim != 2:
        prob_map = prob_map.squeeze()
    # local maxima detection via maximum filter
    size = max(1, int(2 * min_distance + 1))
    local_max = prob_map == maximum_filter(prob_map, size=size)
    peaks = np.where((prob_map >= threshold) & (local_max))
    ys = peaks[0]
    xs = peaks[1]
    coords = list(zip(xs.tolist(), ys.tolist()))  # x,y
    # print(coords)
    return coords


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

def evaluate_one(
    checkpoint: str,
    val_star: str,
    src_dir: str,
    out_dir: str | None = None,
    device: str = "cuda",
    threshold: float = 0.1,
    min_distance: int | None = None,
    max_samples: int | None = None,
    bf16: bool = False,
):
    """
    Evaluate one dataset (one STAR + image_dir).
    Returns: mean_precision, mean_recall, mean_f1, auprc
    """

    device = torch.device(device)

    ckpt = torch.load(checkpoint, map_location=device)
    model = UNet(in_channels=1, out_channels=1)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    
    ds = CryoCRABDataset(val_star, src_dir)
    if max_samples:
        from torch.utils.data import Subset
        ds = Subset(ds, list(range(min(len(ds), max_samples))))

    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=0
    )

    # ---- autocast ----
    if bf16 and device.type == "cuda":
        autocast_ctx = torch.amp.autocast(
            device_type="cuda", dtype=torch.bfloat16
        )
    else:
        autocast_ctx = nullcontext()

    all_prec, all_rec, all_f1 = [], [], []

    # for AUPRC
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for x, y, meta in tqdm(loader, desc="Eval", dynamic_ncols=True):
            x = x.to(device)

            with autocast_ctx:
                out = torch.sigmoid(model(x))
                out = out.detach().cpu()
                if out.dtype in (torch.float16, torch.bfloat16):
                    out = out.float()
                out_np = out.squeeze().numpy()

            heat = y.squeeze().numpy()
            if min_distance is None:
                md = 90
            else:
                md = min_distance

            pred_peaks = extract_peaks(out_np, threshold=threshold, min_distance=md)
            true_peaks = extract_peaks(heat, threshold=0.01, min_distance=1)

            pcoords = [(float(x), float(y)) for x, y in pred_peaks]
            tcoords = [(float(x), float(y)) for x, y in true_peaks]

            p, r, f1 = calculate_metrics(
                pcoords, tcoords, threshold_distance=md
            )
            all_prec.append(p)
            all_rec.append(r)
            all_f1.append(f1)

            true_arr = np.array(tcoords) if len(tcoords) else np.empty((0, 2))
            matched = np.zeros(len(true_arr), dtype=bool)

            for (px, py) in pcoords:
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
        prec_curve, rec_curve, _ = precision_recall_curve(
            all_labels, all_scores
        )
        auprc = auc(rec_curve, prec_curve)
    else:
        auprc = 0.0

    if out_dir is not None:
        out_path = os.path.join(
            out_dir, f"result.txt"
        )
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(f"src_dir: {src_dir}\n")
            f.write(f"Precision: {mean_p:.4f}\n")
            f.write(f"Recall:    {mean_r:.4f}\n")
            f.write(f"F1:        {mean_f1:.4f}\n")
            f.write(f"AUPRC:     {auprc:.4f}\n")

        print(f"Saved → {out_path}")

    return mean_p, mean_r, mean_f1, auprc

def evaluate_all(
    checkpoint: str,
    val_star: str,
    src_dir: str,
    out_dir: str,
    device: str = "cuda",
    threshold: float = 0.1,
    min_distance: int | None = None,
    max_samples: int | None = None,
    bf16: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for empiar_id in sorted(os.listdir(src_dir)):
        if not empiar_id.startswith("empiar_") or "10028" in empiar_id:
            continue
        empiar_path = os.path.join(src_dir, empiar_id)
        if not os.path.isdir(empiar_path):
            continue

        image_dir = os.path.join(empiar_path, "micrograph")
        if not os.path.isdir(image_dir):
            continue

        mrcs = find_mrc_list(image_dir)
        if len(mrcs) == 0:
            raise RuntimeError(f"No .mrc files found in {image_dir}")
        
        star_files = [
            f for f in os.listdir(empiar_path) if f.endswith(".star")
        ]
        if len(star_files) == 0:
            print(f"[Skip] No STAR in {empiar_id}")
            continue

        val_star = os.path.join(empiar_path, star_files[0])

        print(f"\n=== Evaluating {empiar_id} ===")

        p, r, f1, auprc = evaluate_one(
            checkpoint=checkpoint,
            val_star=val_star,
            src_dir=empiar_path,
            out_dir=None,
            device=device,
            threshold=threshold,
            min_distance=min_distance,
            max_samples=max_samples,
            bf16=bf16,
        )
        results[empiar_id] = dict(
            precision=p,
            recall=r,
            f1=f1,
            auprc=auprc,
        )

        out_path = os.path.join(
            out_dir, f"{empiar_id}_result.txt"
        )
        with open(out_path, "w") as f:
            f.write(f"EMPIAR: {empiar_id}\n")
            f.write(f"Precision: {p:.4f}\n")
            f.write(f"Recall:    {r:.4f}\n")
            f.write(f"F1:        {f1:.4f}\n")
            f.write(f"AUPRC:     {auprc:.4f}\n")

        print(f"Saved → {out_path}")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--val-star", type=str, required=True)
    parser.add_argument("--src-dir", type=str, required=True)
    parser.add_argument("--out-dir", default="output/evaluate_results", type=str)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--min-distance", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bfloat16 autocast during evaluation (CUDA-only)",
    )
    parser.add_argument("--mode", default="all", type=str, help="evaluate one or many datasets")
    args = parser.parse_args()
    
    device = torch.device(args.device)
    if args.mode == "single":
        print("Running single-dataset evaluation")
        p, r, f1, auprc = evaluate_one(
            checkpoint=args.checkpoint,
            val_star=args.val_star,
            src_dir=args.src_dir,
            out_dir=args.out_dir,
            device=args.device,
            threshold=args.threshold,
            min_distance=args.min_distance,
            max_samples=args.max_samples,
            bf16=args.bf16,
        )
        print(f"Precision: {p:.4f}")
        print(f"Recall:    {r:.4f}")
        print(f"F1:        {f1:.4f}")
        print(f"AUPRC:     {auprc:.4f}")

    else:
        print("Running EMPIAR datasets evaluation")
        results = evaluate_all(
            checkpoint=args.checkpoint,
            val_star=args.val_star,
            src_dir=args.src_dir,
            out_dir=args.out_dir,
            device=args.device,
            threshold=args.threshold,
            min_distance=args.min_distance,
            max_samples=args.max_samples,
            bf16=args.bf16,
        )

        ps, rs, f1s, auprcs = [], [], [], []
        for v in results.values():
            ps.append(v["precision"])
            rs.append(v["recall"])
            f1s.append(v["f1"])
            auprcs.append(v["auprc"])

        mean_p = np.mean(ps) if ps else 0.0
        mean_r = np.mean(rs) if rs else 0.0
        mean_f1 = np.mean(f1s) if f1s else 0.0
        mean_auprc = np.mean(auprcs) if auprcs else 0.0

        print(f"Precision: {mean_p:.4f}")
        print(f"Recall:    {mean_r:.4f}")
        print(f"F1-score:  {mean_f1:.4f}")
        print(f"AUPRC:     {mean_auprc:.4f}")