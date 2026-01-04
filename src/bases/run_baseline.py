"""CLI helper to fine-tune and evaluate baseline models on CryoCRAB.

This script reuses the shared training/evaluation utilities so the new
baselines can participate in the existing workflow (precision/recall/F1).
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import torch
from torch.utils.data import DataLoader

from ..data_loader import TiledCryoDataset
from ..train import cryo_collate_fn, train_one_epoch, validate
from ..evaluate import evaluate_one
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


def run_training(args) -> str:
    train_ds = TiledCryoDataset(args.train_manifest)
    val_ds = TiledCryoDataset(args.val_manifest)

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
    model = get_model(args.model, in_channels=1, out_channels=1).to(device)
    _maybe_load_pretrained(model, args.pretrained_weights)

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
    os.makedirs(args.save_dir, exist_ok=True)
    best_ckpt = os.path.join(args.save_dir, "best.pt")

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
        val_loss = validate(
            model,
            val_loader,
            criterion,
            device,
            use_bf16=args.bf16,
        )
        print(f"Epoch {epoch} :: train={train_loss:.4f} val={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "model_name": args.model,
                    "best_val": best_val,
                },
                best_ckpt,
            )
            print(f"Saved new best checkpoint → {best_ckpt}")
    return best_ckpt


def run_eval(args, checkpoint_path: str):
    if not args.eval_star or not args.eval_src:
        print("Eval skipped (provide --eval-star and --eval-src to enable)")
        return None

    p, r, f1, auprc = evaluate_one(
        checkpoint=checkpoint_path,
        val_star=args.eval_star,
        src_dir=args.eval_src,
        out_dir=args.eval_out,
        device=args.device,
        threshold=args.threshold,
        min_distance=args.min_distance,
        max_samples=args.max_samples,
        bf16=args.bf16,
        model_name=args.model,
    )
    print(f"Eval → Precision={p:.4f} Recall={r:.4f} F1={f1:.4f} AUPRC={auprc:.4f}")
    return p, r, f1, auprc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune/eval baseline models")
    parser.add_argument(
        "--model", type=str, default="topaz", choices=list(available_models())
    )
    parser.add_argument(
        "--train-manifest",
        type=str,
        required=False,
        help="CSV manifest for training tiles",
    )
    parser.add_argument(
        "--val-manifest",
        type=str,
        required=False,
        help="CSV manifest for validation tiles",
    )
    parser.add_argument("--eval-star", type=str, help="STAR file for evaluation")
    parser.add_argument(
        "--eval-src", type=str, help="Dataset root containing micrograph folder"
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
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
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
