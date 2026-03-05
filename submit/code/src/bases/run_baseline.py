"""CLI helper to fine-tune and evaluate baseline models on CryoCRAB.

This script reuses the shared training/evaluation utilities so the new
baselines can participate in the existing workflow (precision/recall/F1).
"""

from __future__ import annotations

import argparse
import os
import glob
from typing import Optional

import torch
from torch.utils.data import DataLoader

from ..data_loader import TiledCryoDataset
from ..train import cryo_collate_fn, train_one_epoch, validate
from ..evaluate import evaluate_manifest, evaluate_manifests
from ..models import get_model, available_models


def _maybe_load_pretrained(model: torch.nn.Module, path: Optional[str]) -> None:
    if not path:
        return
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pretrained weights not found: {path}")
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[Pretrain] Missing keys: {missing}")
    if unexpected:
        print(f"[Pretrain] Unexpected keys: {unexpected}")
    print(f"Loaded pretrained weights from {path}")


def _write_model_summary(model: torch.nn.Module, ds: TiledCryoDataset, save_dir: str):
    """Emit a torchinfo summary to torchinfo.txt if torchinfo is installed."""

    try:
        from torchinfo import summary as torchinfo_summary
    except Exception:
        print("torchinfo not installed; skipping torchinfo summary")
        return

    h = w = 128
    try:
        if hasattr(ds, "df") and len(ds.df) > 0:
            first = ds.df.iloc[0]
            h = int(first.get("height", h))
            w = int(first.get("width", w))
        elif len(ds) > 0:
            x0, _, _ = ds[0]
            h, w = int(x0.shape[-2]), int(x0.shape[-1])
    except Exception:
        pass

    try:
        device = next(model.parameters()).device
    except Exception:
        device = torch.device("cpu")

    try:
        summary_str = str(
            torchinfo_summary(
                model,
                input_size=(1, 1, h, w),
                device=device,
                col_names=(
                    "input_size",
                    "output_size",
                    "num_params",
                    "mult_adds",
                ),
                verbose=0,
            )
        )
        out_path = os.path.join(save_dir, "torchinfo.txt")
        with open(out_path, "w") as f:
            f.write(summary_str)
        print(f"Saved torchinfo summary → {out_path}")
    except Exception as e:
        print(f"Warning: failed to write torchinfo summary: {e}")


def _resolve_manifest_inputs(arg: str, pattern: str, split_label: str) -> list[str]:
    """
    Accept CSV paths, directories, or comma-separated values and return a list of CSVs.

    - File path → added directly
    - Directory → glob recursively for the given pattern (e.g., manifest_train.csv)
    - Comma-separated list → mix of files and directories
    """

    if not arg:
        raise ValueError(f"--{split_label}-manifest is required")

    parts = [p.strip() for p in arg.split(",") if p.strip()]
    resolved: list[str] = []

    for p in parts:
        if os.path.isdir(p):
            matches = sorted(
                glob.glob(os.path.join(p, "**", pattern), recursive=True)
            )
            if not matches:
                raise RuntimeError(f"No {pattern} found under directory: {p}")
            resolved.extend(matches)
        elif os.path.isfile(p):
            resolved.append(p)
        else:
            raise FileNotFoundError(f"Manifest path not found: {p}")

    if not resolved:
        raise RuntimeError(f"No manifests resolved for --{split_label}-manifest")

    print(
        f"Resolved {len(resolved)} {split_label} manifest(s) using pattern '{pattern}'"
    )
    return resolved


def run_training(args) -> str:
    train_manifests = _resolve_manifest_inputs(
        args.train_manifest, pattern=args.train_pattern, split_label="train"
    )
    val_manifests = _resolve_manifest_inputs(
        args.val_manifest, pattern=args.val_pattern, split_label="val"
    )

    train_ds = TiledCryoDataset(train_manifests, cache_ratio=args.cache_ratio)
    val_ds = TiledCryoDataset(val_manifests, cache_ratio=args.cache_ratio)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=cryo_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=cryo_collate_fn,
    )

    device = torch.device(args.device)
    from ..utils import get_autocast_device_type

    autocast_dev = get_autocast_device_type(device)
    if args.bf16:
        if autocast_dev is None:
            print(
                f"Warning: BF16 requested but device {device} not recognized/supported; autocast disabled."
            )
        else:
            print(
                f"Using BF16 autocast for training/validation (autocast_device={autocast_dev})"
            )
    else:
        print("BF16 autocast disabled for training/validation")
    os.makedirs(args.save_dir, exist_ok=True)

    model_kwargs = dict(in_channels=1, out_channels=1)
    width_mult = float(args.model_width_mult)
    if width_mult <= 0:
        raise ValueError("--model-width-mult must be positive")

    if args.model in ("enhanced-unet", "enhanced", "unet-enhanced"):
        base_features = (64, 64, 128, 256, 384)
        features = tuple(max(8, int(round(f * width_mult))) for f in base_features)
        bottleneck = max(32, int(round(768 * width_mult)))
        model_kwargs["features"] = features
        model_kwargs["bottleneck_channels"] = bottleneck
    elif args.model in ("vanilla-unet", "vanilla", "unet-vanilla"):
        base_features = [64, 128, 256, 384]
        features = [max(8, int(round(f * width_mult))) for f in base_features]
        model_kwargs["features"] = features
    elif args.model in ("topaz", "cryo-topaz"):
        model_kwargs.update(
            base_channels=args.topaz_base_channels,
            num_blocks=args.topaz_num_blocks,
            dropout=args.topaz_dropout,
            width_mult=width_mult,
        )
    elif args.model in ("cryolo", "cryo-yolo"):
        model_kwargs.update(
            base_channels=args.cryolo_base_channels,
            width_mult=width_mult,
        )

    model = get_model(args.model, **model_kwargs).to(device)
    _maybe_load_pretrained(model, args.pretrained_weights)
    _write_model_summary(model, train_ds, args.save_dir)
    try:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Model params: {total_params/1e6:.2f}M")
    except Exception:
        pass

    if args.pos_weight != 1.0:
        print(f"Using BCEWithLogitsLoss with pos_weight={args.pos_weight}")
        pos_weight_tensor = torch.tensor([args.pos_weight], device=device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    else:
        criterion = torch.nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    scaler = None
    if args.bf16 and args.grad_scaling and autocast_dev is not None:
        try:
            scaler = torch.amp.GradScaler(device=autocast_dev)
        except Exception:
            try:
                if autocast_dev == "cuda":
                    scaler = torch.cuda.amp.GradScaler()
                else:
                    scaler = None
            except Exception:
                scaler = None
        if scaler is None:
            print(
                "Warning: gradient scaling requested but not available for this device; continuing without scaler"
            )

    best_val = float("inf")
    best_ckpt = os.path.join(args.save_dir, "best.pt")
    last_ckpt = os.path.join(args.save_dir, "last.pt")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            use_bf16=args.bf16,
            scaler=scaler,
        )
        val_loss, val_f1 = validate(
            model,
            val_loader,
            criterion,
            device,
            use_bf16=args.bf16,
        )
        print(f"Epoch {epoch} :: train={train_loss:.4f} val={val_loss:.4f} val_f1={val_f1:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "model_name": args.model,
                    "best_val": best_val,
                    "val_f1": val_f1,
                },
                best_ckpt,
            )
            print(f"Saved new best checkpoint → {best_ckpt}")
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "model_name": args.model,
                "val_loss": val_loss,
                "val_f1": val_f1,
                "best_val": best_val,
            },
            last_ckpt,
        )
        print(f"Saved last checkpoint → {last_ckpt}")
    return best_ckpt


def run_eval(args, checkpoint_path: str):
    if args.eval_manifest:
        p, r, f1, auprc = evaluate_manifest(
            checkpoint=checkpoint_path,
            manifest_csv=args.eval_manifest,
            out_dir=args.eval_out,
            device=args.device,
            threshold=args.threshold,
            min_distance=args.min_distance,
            max_samples=args.max_samples,
            bf16=args.bf16,
            model_name=args.model,
        )
        print(
            f"Eval (single manifest) → Precision={p:.4f} Recall={r:.4f} F1={f1:.4f} AUPRC={auprc:.4f}"
        )
        return p, r, f1, auprc

    if args.eval_root:
        results, summary = evaluate_manifests(
            checkpoint=checkpoint_path,
            data_root=args.eval_root,
            out_dir=args.eval_out,
            device=args.device,
            threshold=args.threshold,
            min_distance=args.min_distance,
            max_samples=args.max_samples,
            bf16=args.bf16,
            model_name=args.model,
            manifest_pattern=args.manifest_pattern,
        )
        print(
            "Eval (root) → "
            f"Precision={summary['precision']:.4f} Recall={summary['recall']:.4f} "
            f"F1={summary['f1']:.4f} AUPRC={summary['auprc']:.4f}"
        )
        return results, summary

    print("Eval skipped (provide --eval-manifest or --eval-root to enable)")
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune/eval baseline models")
    parser.add_argument(
        "--model", type=str, default="topaz", choices=list(available_models())
    )
    parser.add_argument(
        "--model-width-mult",
        type=float,
        default=1.0,
        help="Scale factor to widen model channels (mirrors train.py)",
    )
    parser.add_argument(
        "--train-manifest",
        type=str,
        required=False,
        help="CSV path, directory, or comma-separated list for training manifests (will glob recursively using --train-pattern)",
    )
    parser.add_argument(
        "--val-manifest",
        type=str,
        required=False,
        help="CSV path, directory, or comma-separated list for validation manifests (will glob recursively using --val-pattern)",
    )
    parser.add_argument(
        "--train-pattern",
        type=str,
        default="manifest_train.csv",
        help="Filename to match inside directories passed to --train-manifest",
    )
    parser.add_argument(
        "--val-pattern",
        type=str,
        default="manifest_eval.csv",
        help="Filename to match inside directories passed to --val-manifest",
    )
    parser.add_argument(
        "--eval-manifest",
        type=str,
        help="Path to a tiled manifest (manifest_eval.csv) for evaluation",
    )
    parser.add_argument(
        "--eval-root",
        type=str,
        help="Root directory containing manifest_eval.csv files (will recurse)",
    )
    parser.add_argument(
        "--manifest-pattern",
        type=str,
        default="manifest_eval.csv",
        help="Filename pattern to match when using --eval-root",
    )
    parser.add_argument(
        "--eval-out",
        type=str,
        default="output/baseline_eval",
        help="Directory to write eval metrics",
    )
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--min-distance", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=1.0,
        help="Positive weight multiplier for BCEWithLogitsLoss (default: 1.0)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--bf16",
        dest="bf16",
        action="store_true",
        default=True,
        help="Enable bfloat16 mixed precision (autocast). Enabled by default; will attempt bfloat16 autocast on the selected device.",
    )
    parser.add_argument(
        "--no-bf16",
        dest="bf16",
        action="store_false",
        help="Disable bfloat16 mixed precision.",
    )
    parser.add_argument("--grad-scaling", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--cache-ratio",
        type=float,
        default=0.0,
        help="Fraction of the dataset to cache in RAM (0-1)",
    )
    parser.add_argument(
        "--topaz-base-channels",
        type=int,
        default=384,
        help="Base channel width for TopazNet before width scaling",
    )
    parser.add_argument(
        "--topaz-num-blocks",
        type=int,
        default=6,
        help="Number of dilated residual blocks in TopazNet",
    )
    parser.add_argument(
        "--topaz-dropout",
        type=float,
        default=0.05,
        help="Dropout rate inside TopazNet blocks",
    )
    parser.add_argument(
        "--cryolo-base-channels",
        type=int,
        default=112,
        help="Base channel width for CryoloNet before width scaling",
    )
    parser.add_argument("--save-dir", type=str, default="checkpoints/baselines")
    parser.add_argument(
        "--pretrained-weights",
        type=str,
        help="Optional path to matured pretrained weights",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        help="Skip training and evaluate an existing checkpoint",
    )
    parser.add_argument(
        "--eval-only", action="store_true", help="Do not train; just run evaluation"
    )

    args = parser.parse_args()

    # Resolve checkpoint path
    ckpt_path = args.checkpoint
    if not args.eval_only:
        if not args.train_manifest or not args.val_manifest:
            raise ValueError(
                "--train-manifest and --val-manifest are required unless --eval-only is set"
            )
        ckpt_path = run_training(args)

    if ckpt_path is None:
        raise ValueError("No checkpoint available for evaluation")

    run_eval(args, ckpt_path)
