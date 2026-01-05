"""Generate Precision-Recall curves for multiple checkpoints and save a plot.

Example:
    python scripts/plot_pr_curves.py \
        --data-root data/ds4_tiled \
        --device xpu \
        --output report/figures/pr_curve.png \
        --run label="Enhanced U-Net (1.0x)",ckpt=checkpoints/ds4/enhanced-unet/best.pt,arch=enhanced-unet,color=#2563eb,style=- \
        --run label="Vanilla U-Net (1.0x)",ckpt=checkpoints/ds4/vanilla-unet/best.pt,arch=vanilla-unet,color=#f97316,style=-- \
        --run label="Cryolo (0.75x)",ckpt=checkpoints/baselines/cryolo-ds4/best.pt,arch=cryolo,color=#22c55e,style=: \
        --run label="Topaz (ds4)",ckpt=checkpoints/baselines/topaz-ds4/best.pt,arch=topaz,color=#a855f7,style=-.
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import TiledCryoDataset
from src.evaluate import _resolve_min_distance, detect_particles
from src.models import available_models, get_model
from src.utils import get_autocast_device_type


@dataclass
class RunConfig:
    label: str
    checkpoint: str
    arch: str | None = None
    color: str | None = None
    style: str = "-"


def parse_run(raw: str) -> RunConfig:
    """Parse a --run string like 'label=Enhanced,ckpt=path,arch=enhanced-unet,color=#123456,style=--'."""

    parts = {}
    for chunk in raw.split(","):
        if "=" not in chunk:
            continue
        k, v = chunk.split("=", 1)
        parts[k.strip()] = v.strip()

    if "label" not in parts or "ckpt" not in parts:
        raise ValueError("Each --run needs at least label=... and ckpt=... entries")

    return RunConfig(
        label=parts["label"],
        checkpoint=parts["ckpt"],
        arch=parts.get("arch"),
        color=parts.get("color"),
        style=parts.get("style", "-"),
    )


def find_manifests(data_root: str, manifest_pattern: str) -> List[str]:
    manifest_paths: List[str] = []
    for root, _, files in os.walk(data_root):
        for fname in files:
            if fname == manifest_pattern:
                manifest_paths.append(os.path.join(root, fname))
    return sorted(manifest_paths)


def load_model(checkpoint: str, device: torch.device, arch: str | None) -> tuple[torch.nn.Module, str]:
    ckpt = torch.load(checkpoint, map_location=device)
    resolved_arch = arch or ckpt.get("model_name") or "enhanced-unet"
    model_cfg = dict(ckpt.get("model_cfg") or {})
    model_cfg.setdefault("in_channels", 1)
    model_cfg.setdefault("out_channels", 1)
    model = get_model(resolved_arch, **model_cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, resolved_arch


def collect_scores_labels(
    model: torch.nn.Module,
    manifests: Iterable[str],
    device: torch.device,
    threshold: float,
    min_distance: int | None,
    max_samples: int | None,
    bf16: bool,
) -> tuple[List[float], List[int]]:
    all_scores: List[float] = []
    all_labels: List[int] = []

    autocast_ctx = nullcontext()
    if bf16:
        dev_type = get_autocast_device_type(device)
        if dev_type:
            autocast_ctx = torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16)

    for manifest_path in manifests:
        ds: Iterable = TiledCryoDataset(manifest_path)
        if max_samples is not None:
            ds = Subset(ds, list(range(min(len(ds), max_samples))))
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

        for x, y, meta in tqdm(loader, desc=f"PR {os.path.basename(os.path.dirname(manifest_path))}", leave=False):
            meta0 = meta[0] if isinstance(meta, list) and meta else meta
            md = _resolve_min_distance(min_distance, meta0, fallback=90)

            x = x.to(device, dtype=torch.float32)

            with torch.no_grad(), autocast_ctx:
                out = torch.sigmoid(model(x))
                out = out.detach().cpu()
                if out.dtype in (torch.float16, torch.bfloat16):
                    out = out.float()
                out_np = out.squeeze().numpy()

            heat = y.to(torch.float32).squeeze().numpy()
            pcoords = detect_particles(out_np, threshold=threshold, min_distance=md)
            tcoords = detect_particles(heat, threshold=0.01, min_distance=1)

            true_arr = np.array(tcoords) if len(tcoords) else np.empty((0, 2))
            matched = np.zeros(len(true_arr), dtype=bool)

            for px, py in pcoords:
                score = out_np[int(py), int(px)]
                label = 0
                if len(true_arr):
                    dists = np.sqrt(np.sum((true_arr - np.array([px, py])) ** 2, axis=1))
                    idx = int(np.argmin(dists)) if len(dists) else 0
                    if len(dists) and dists[idx] <= md and not matched[idx]:
                        label = 1
                        matched[idx] = True
                all_scores.append(float(score))
                all_labels.append(int(label))

    return all_scores, all_labels


def compute_pr_curve(scores: List[float], labels: List[int]) -> tuple[np.ndarray, np.ndarray, float]:
    if len(set(labels)) < 2:
        precision = np.array([1.0])
        recall = np.array([0.0])
        return precision, recall, 0.0
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = float(auc(recall, precision))
    return precision, recall, auprc


def plot_curves(curves, output_path: str, title: str):
    plt.figure(figsize=(6, 4), dpi=200)
    for curve in curves:
        label = f"{curve['label']} (AUPRC={curve['auprc']:.3f})"
        plt.plot(
            curve["recall"],
            curve["precision"],
            label=label,
            color=curve.get("color"),
            linestyle=curve.get("style", "-"),
            linewidth=2.0,
        )
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.grid(True, linestyle=":", linewidth=0.7)
    plt.legend(loc="lower left", fontsize=8)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot PR curves across models")
    parser.add_argument("--data-root", type=str, required=True, help="Root containing manifest_eval.csv files")
    parser.add_argument("--output", type=str, default="report/figures/pr_curve.png", help="Path to save the plot")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--manifest-pattern", type=str, default="manifest_eval.csv")
    parser.add_argument("--threshold", type=float, default=0.1, help="Peak detection threshold on probability maps")
    parser.add_argument("--min-distance", type=int, default=None, help="Minimum distance for NMS")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples per manifest for quick runs")
    parser.add_argument("--no-bf16", dest="bf16", action="store_false", default=True, help="Disable bfloat16 autocast")
    parser.add_argument(
        "--run",
        action="append",
        help="Run config as label=...,ckpt=...,arch=...,color=...,style=... (arch optional; color/style optional)",
    )
    args = parser.parse_args()

    device = torch.device(args.device)

    manifests = find_manifests(args.data_root, args.manifest_pattern)
    if not manifests:
        raise RuntimeError(f"No manifests named '{args.manifest_pattern}' found under {args.data_root}")

    runs: List[RunConfig]
    if args.run:
        runs = [parse_run(r) for r in args.run]
    else:
        runs = [
            RunConfig(
                label="Enhanced U-Net (1.0x)",
                checkpoint="checkpoints/ds4/enhanced-unet/best.pt",
                arch="enhanced-unet",
                color="#2563eb",
                style="-",
            ),
            RunConfig(
                label="Vanilla U-Net (1.0x)",
                checkpoint="checkpoints/ds4/vanilla-unet/best.pt",
                arch="vanilla-unet",
                color="#f97316",
                style="--",
            ),
            RunConfig(
                label="Cryolo (0.75x)",
                checkpoint="checkpoints/baselines/cryolo-ds4/best.pt",
                arch="cryolo",
                color="#22c55e",
                style=":",
            ),
            RunConfig(
                label="Topaz (ds4)",
                checkpoint="checkpoints/baselines/topaz-ds4/best.pt",
                arch="topaz",
                color="#a855f7",
                style="-.",
            ),
        ]

    curves = []
    for run in runs:
        if run.arch and run.arch not in available_models():
            raise ValueError(
                f"Unknown model '{run.arch}'. Choose from: {', '.join(available_models())}"
            )
        model, resolved_arch = load_model(run.checkpoint, device, run.arch)
        print(f"Loaded {run.label} ({resolved_arch}) from {run.checkpoint}")

        scores, labels = collect_scores_labels(
            model=model,
            manifests=manifests,
            device=device,
            threshold=args.threshold,
            min_distance=args.min_distance,
            max_samples=args.max_samples,
            bf16=args.bf16,
        )
        precision, recall, auprc = compute_pr_curve(scores, labels)
        curves.append(
            {
                "label": run.label,
                "precision": precision,
                "recall": recall,
                "auprc": auprc,
                "color": run.color,
                "style": run.style,
            }
        )
        print(f"AUPRC for {run.label}: {auprc:.4f} (N={len(labels)})")

    plot_curves(curves, args.output, title="Precision-Recall Curves")
    print(f"Saved plot → {args.output}")


if __name__ == "__main__":
    main()
