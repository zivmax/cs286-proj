"""
Training loop for the Cryo-EM U-Net.
"""

import os
import argparse
import csv
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from contextlib import nullcontext

from .data_loader import TiledCryoDataset
from .models import available_models, get_model
from .evaluate import detect_particles, calculate_metrics, _resolve_min_distance


def cryo_collate_fn(batch):
    xs = []
    ys = []
    metas = []
    for x, y, meta in batch:
        xs.append(x)
        ys.append(y)
        metas.append(meta)
    xs = torch.stack(xs, dim=0)
    ys = torch.stack(ys, dim=0)
    return xs, ys, metas


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    use_bf16: bool = False,
    scaler: torch.amp.GradScaler | None = None,
):
    model.train()
    total_loss = 0.0
    count = 0
    if use_bf16:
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

    for x, y, _ in tqdm(loader, desc="Train", leave=False, dynamic_ncols=True):
        x = x.to(device)
        y = y.to(device)
        if not use_bf16:
            x = x.float()
            y = y.float()
        with autocast_ctx:
            out = model(x)
            loss = criterion(out, y)

        # print(x.shape, out.shape)
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item())
        count += 1
    return total_loss / max(1, count)


def validate(
    model,
    loader,
    criterion,
    device,
    use_bf16: bool = False,
    det_threshold: float = 0.5,
    gt_threshold: float = 0.01,
    min_distance: int | None = None,
    fallback_min_distance: int = 90,
):
    model.eval()
    total_loss = 0.0
    count = 0
    all_f1: list[float] = []
    if use_bf16:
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

    with torch.no_grad():
        for x, y, metas in tqdm(loader, desc="Val", leave=False, dynamic_ncols=True):
            x = x.to(device)
            y = y.to(device)
            if not use_bf16:
                x = x.float()
                y = y.float()
            with autocast_ctx:
                out = model(x)
                loss = criterion(out, y)
            # print(x.shape, out.shape)
            total_loss += float(loss.item())
            count += 1

            # Detection-level metrics: find picked particles and match to ground truth
            probs = torch.sigmoid(out).detach().cpu()
            targets = y.detach().cpu()

            batch_size = probs.shape[0]
            for i in range(batch_size):
                meta_i = metas[i] if isinstance(metas, list) else metas
                md = _resolve_min_distance(min_distance, meta_i, fallback_min_distance)

                out_np = probs[i].float().squeeze().numpy()
                tgt_np = targets[i].float().squeeze().numpy()

                pcoords = detect_particles(
                    out_np, threshold=det_threshold, min_distance=md
                )
                tcoords = detect_particles(
                    tgt_np, threshold=gt_threshold, min_distance=1
                )

                _, _, f1 = calculate_metrics(pcoords, tcoords, threshold_distance=md)
                all_f1.append(f1)

    val_f1 = float(np.mean(all_f1)) if all_f1 else 0.0
    return total_loss / max(1, count), val_f1


def save_checkpoint(state, path):
    torch.save(state, path)


def load_history(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", newline="") as f:
            reader = csv.DictReader(f)
            return [
                {
                    "epoch": int(r["epoch"]),
                    "train_loss": float(r["train_loss"]),
                    "val_loss": float(r["val_loss"]),
                    "val_f1": (
                        float(r["val_f1"])
                        if r.get("val_f1") not in (None, "")
                        else None
                    ),
                }
                for r in reader
                if r.get("epoch") not in (None, "")
            ]
    except Exception as e:
        print(f"Warning: failed to load history from {path}: {e}")
    return []


def save_history(path: str, history: list[dict]):
    # Persist training/validation history for downstream visualization
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_f1"])
        for row in history:
            val_f1 = row.get("val_f1", None)
            writer.writerow(
                [
                    row["epoch"],
                    row["train_loss"],
                    row["val_loss"],
                    "" if val_f1 is None else val_f1,
                ]
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root", type=str, default="data", help="Root dataset folder"
    )
    parser.add_argument(
        "--train-manifest", type=str, help="CSV manifest of training tiles"
    )
    parser.add_argument(
        "--val-manifest", type=str, help="CSV manifest of validation tiles"
    )
    parser.add_argument("--epochs", type=int, default=50)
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
    parser.add_argument(
        "--grad-scaling",
        action="store_true",
        help="Enable gradient scaling (torch.amp.GradScaler) when using bf16 on CUDA. Recommended to maintain stability.",
    )
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint in --checkpoint-dir (uses best.pt)",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        help="Path to checkpoint to resume from (overrides --resume)",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--cache-ratio",
        type=float,
        default=0.0,
        help="Fraction of dataset to cache in RAM (0.0-1.0)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="enhanced-unet",
        choices=list(available_models()),
        help="Which model architecture to use",
    )
    parser.add_argument(
        "--model-width-mult",
        type=float,
        default=1,
        help="Scale factor to multiply model channel counts (e.g., 1.25 increases channels by 25 percent)",
    )
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=1.0,
        help="Weight for positive class in BCE loss (to handle class imbalance)",
    )
    parser.add_argument(
        "--early-stop-metric",
        type=str,
        default="val_f1",
        choices=["val_loss", "val_f1"],
        help="Metric to use for early stopping (default: val_f1)",
    )
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    def resolve_manifests(split: str, provided: str | None) -> list[str]:
        if provided:
            return [provided]

        import glob

        pattern = os.path.join(args.data_root, f"**/manifest_{split}.csv")
        matches = sorted(glob.glob(pattern, recursive=True))
        if len(matches) == 0:
            raise RuntimeError(
                f"No manifest_{split}.csv found under {args.data_root}; run preprocess.py first"
            )
        return matches

    train_manifests = resolve_manifests("train", args.train_manifest)
    val_manifests = resolve_manifests("eval", args.val_manifest)

    train_ds = TiledCryoDataset(train_manifests, cache_ratio=args.cache_ratio)
    val_ds = TiledCryoDataset(val_manifests, cache_ratio=args.cache_ratio)

    if args.max_samples:
        # wrap small subsets
        from torch.utils.data import Subset

        train_ds = Subset(train_ds, list(range(min(len(train_ds), args.max_samples))))
        val_ds = Subset(val_ds, list(range(min(len(val_ds), args.max_samples))))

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
    from .utils import get_autocast_device_type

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

    # Resolve checkpoint path early so we can instantiate the matching model
    start_epoch = 1
    ckpt = None
    ckpt_model_name = args.model
    if args.resume_from:
        ckpt_path = args.resume_from
    elif args.resume:
        ckpt_path = os.path.join(args.checkpoint_dir, "best.pt")
    else:
        ckpt_path = None

    if ckpt_path and os.path.exists(ckpt_path):
        print(f"Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        ckpt_model_name = ckpt.get("model_name", ckpt_model_name)
        if args.model != ckpt_model_name:
            print(
                f"Checkpoint saved with model '{ckpt_model_name}'; overriding --model '{args.model}' to match checkpoint"
            )
    elif ckpt_path:
        print(f"Requested resume checkpoint not found at {ckpt_path}; starting fresh")

    # Build model kwargs with optional scaling of channel widths
    model_kwargs = dict(in_channels=1, out_channels=1)
    mult = float(args.model_width_mult)
    if ckpt_model_name in ("enhanced-unet", "enhanced", "unet-enhanced"):
        base_features = (64, 64, 128, 256, 384)
        features = tuple(max(8, int(round(f * mult))) for f in base_features)
        bottleneck = max(32, int(round(768 * mult)))
        model_kwargs["features"] = features
        model_kwargs["bottleneck_channels"] = bottleneck
    elif ckpt_model_name in ("vanilla-unet", "vanilla", "unet-vanilla"):
        base_features = [64, 128, 256, 384]
        features = [max(8, int(round(f * mult))) for f in base_features]
        model_kwargs["features"] = features
    # Instantiate model with kwargs
    model = get_model(ckpt_model_name, **model_kwargs)
    model = model.to(device)

    # Save model summary and training hyperparameters under checkpoint dir
    try:
        try:
            from torchinfo import summary as torchinfo_summary
        except Exception:
            torchinfo_summary = None
        # Prefer manifest-provided tile size when available
        h = 128
        w = 128
        try:
            if hasattr(train_ds, "df") and len(train_ds.df) > 0:
                first = train_ds.df.iloc[0]
                h = int(first.get("height", h))
                w = int(first.get("width", w))
            elif len(train_ds) > 0:
                x0, _, _ = train_ds[0]
                h = int(x0.shape[-2])
                w = int(x0.shape[-1])
        except Exception:
            pass
        torchinfo_txt = "torchinfo not available\n"
        if torchinfo_summary is not None:
            try:
                summary = torchinfo_summary(model, input_size=(1, 1, h, w), verbose=0)
                torchinfo_txt = str(summary)
            except Exception as e:
                torchinfo_txt = f"Failed to generate torchinfo summary: {e}\n"
        with open(os.path.join(args.checkpoint_dir, "torchinfo.txt"), "w") as f:
            f.write(torchinfo_txt)
        # Write hyperparams to file
        hyperpath = os.path.join(args.checkpoint_dir, "training_hyperparams.txt")
        with open(hyperpath, "w") as f:
            f.write("Training hyperparameters:\n")
            for k, v in sorted(vars(args).items()):
                f.write(f"{k}: {v}\n")
            f.write("\nModel kwargs:\n")
            for k, v in sorted(model_kwargs.items()):
                f.write(f"{k}: {v}\n")
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            f.write(
                f"\nTotal params: {total_params}\nTrainable params: {trainable_params}\n"
            )
    except Exception as e:
        print(f"Warning: failed to write model/hyperparam metadata: {e}")

    if args.pos_weight != 1.0:
        print(f"Using BCEWithLogitsLoss with pos_weight={args.pos_weight}")
        pos_weight_tensor = torch.tensor([args.pos_weight], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scaler = None
    # Initialize gradient scaler only if requested and runtime/autocast device supports it
    if args.bf16 and args.grad_scaling and autocast_dev is not None:
        try:
            # Try device-aware GradScaler (newer PyTorch)
            scaler = torch.amp.GradScaler(device=autocast_dev)
        except Exception:
            try:
                # Fallback to CUDA GradScaler when appropriate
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

    best_val = float("inf") if args.early_stop_metric == "val_loss" else float("-inf")
    patience = args.patience
    no_improve = 0
    history_path = os.path.join(args.checkpoint_dir, "training_history.csv")
    history: list[dict] = []

    if args.resume or args.resume_from:
        history = load_history(history_path)
    else:
        # fresh run; clear any stale history
        if os.path.exists(history_path):
            try:
                os.remove(history_path)
            except OSError:
                pass

    if ckpt is not None:
        if "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
        if "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
                for state in optimizer.state.values():
                    for k, v in list(state.items()):
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(device)
            except Exception as e:
                print(f"Warning: failed to load optimizer state: {e}")
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("best_val", best_val))
        no_improve = int(ckpt.get("no_improve", 0))
        print(
            f"Resuming from epoch {start_epoch}, best_val={best_val}, no_improve={no_improve}"
        )

    if history:
        history = [h for h in history if int(h.get("epoch", 0)) < start_epoch]
        save_history(history_path, history)

    for epoch in range(start_epoch, args.epochs + 1):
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
            model, val_loader, criterion, device, use_bf16=args.bf16
        )
        print(
            f"Epoch {epoch} Train Loss: {train_loss:.5f} Val Loss: {val_loss:.5f} Val F1: {val_f1:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_f1": val_f1,
            }
        )
        save_history(history_path, history)

        # Save latest checkpoint (always available as last.pt)
        last_ckpt = os.path.join(args.checkpoint_dir, "last.pt")
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val": best_val,
                "no_improve": no_improve,
                "model_name": args.model,
                "model_cfg": model_kwargs,
                "train_args": {
                    "lr": args.lr,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "model_width_mult": args.model_width_mult,
                },
            },
            last_ckpt,
        )
        print(f"Saved last checkpoint: {last_ckpt}")

        # Early stopping
        current_val = val_loss if args.early_stop_metric == "val_loss" else val_f1
        improved = False
        if args.early_stop_metric == "val_loss":
            if current_val < best_val:
                improved = True
        else:
            if current_val > best_val:
                improved = True

        if improved:
            best_val = current_val
            no_improve = 0
            ckpt = os.path.join(args.checkpoint_dir, "best.pt")
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val": best_val,
                    "no_improve": no_improve,
                    "model_name": args.model,
                    "model_cfg": model_kwargs,
                    "train_args": {
                        "lr": args.lr,
                        "batch_size": args.batch_size,
                        "epochs": args.epochs,
                        "model_width_mult": args.model_width_mult,
                    },
                },
                ckpt,
            )
            print(f"Saved best checkpoint: {ckpt}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping triggered")
                break

    print("Training finished")


if __name__ == "__main__":
    main()
