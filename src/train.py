"""
Training loop for the Cryo-EM U-Net.
"""

import os
import argparse
import csv

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from contextlib import nullcontext

from data_loader import CryoCRABDataset
from model import UNet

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
    if use_bf16 and device.type == "cuda":
        autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        autocast_ctx = nullcontext()

    for x, y, _ in tqdm(loader, desc="Train", leave=False, dynamic_ncols=True):
        x = x.to(device)
        y = y.to(device)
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


def validate(model, loader, criterion, device, use_bf16: bool = False):
    model.eval()
    total_loss = 0.0
    count = 0
    if use_bf16 and device.type == "cuda":
        autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        autocast_ctx = nullcontext()

    with torch.no_grad():
        for x, y, _ in tqdm(loader, desc="Val", leave=False, dynamic_ncols=True):
            x = x.to(device)
            y = y.to(device)
            with autocast_ctx:
                out = model(x)
                loss = criterion(out, y)
            # print(x.shape, out.shape)
            total_loss += float(loss.item())
            count += 1
    return total_loss / max(1, count)


def save_checkpoint(state, path):
    torch.save(state, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root", type=str, default="data", help="Root dataset folder"
    )
    parser.add_argument("--boxsize-csv", type=str, default="data/boxsize.csv")
    parser.add_argument(
        "--train-star", type=str, required=False, help="train star file"
    )
    parser.add_argument("--val-star", type=str, required=False, help="val star file")
    parser.add_argument(
        "--image-dir", type=str, required=False, help="image root folder"
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bfloat16 mixed precision (autocast). Only supported on CUDA devices.",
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
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # If not provided train-star/val-star, search under data for *_train.star, *_eval.star
    train_star = args.train_star
    val_star = args.val_star
    if train_star is None:
        # find a train star in data
        import glob

        globlist = glob.glob(
            os.path.join(args.data_root, "**/*_train.star"), recursive=True
        )
        if len(globlist) == 0:
            raise RuntimeError("No train.star found under data root")
        train_star = globlist[0]
    if val_star is None:
        import glob

        globlist = glob.glob(
            os.path.join(args.data_root, "**/*_eval.star"), recursive=True
        )
        if len(globlist) == 0:
            raise RuntimeError("No eval.star found under data root")
        val_star = globlist[0]
    if args.image_dir is None:
        # common case: images are near the star
        # guess image_dir as the parent directory of star file
        args.image_dir = os.path.dirname(train_star)

    train_ds = CryoCRABDataset(train_star, args.image_dir, boxsize_csv=args.boxsize_csv)
    val_ds = CryoCRABDataset(val_star, args.image_dir, boxsize_csv=args.boxsize_csv)

    if args.max_samples:
        # wrap small subsets
        from torch.utils.data import Subset

        train_ds = Subset(train_ds, list(range(min(len(train_ds), args.max_samples))))
        val_ds = Subset(val_ds, list(range(min(len(val_ds), args.max_samples))))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=cryo_collate_fn
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=cryo_collate_fn
    )

    device = torch.device(args.device)
    if args.bf16 and device.type != "cuda":
        print("Warning: --bf16 specified but device is not CUDA; BF16 autocast disabled.")
    elif args.bf16 and device.type == "cuda":
        print("Using BF16 autocast for training/validation (CUDA device detected)")

    model = UNet(in_channels=1, out_channels=1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scaler = None
    if args.bf16 and args.grad_scaling and device.type == "cuda":
        # Use torch.amp.GradScaler; torch.cuda.amp.GradScaler is deprecated
        try:
            scaler = torch.amp.GradScaler(device="cuda")
        except Exception:
            # Fallback for older PyTorch versions
            scaler = torch.cuda.amp.GradScaler()

    best_val = float("inf")
    patience = args.patience
    no_improve = 0
    log_path = os.path.join(args.checkpoint_dir, "training_log.csv")

    # Initialize or resume CSV log
    if os.path.exists(log_path) and (args.resume or args.resume_from):
        # do not overwrite the existing log - append
        print(f"Resuming; appending training log at {log_path}")
    else:
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss"])

    # Optionally load checkpoint to resume
    start_epoch = 1
    if args.resume_from:
        ckpt_path = args.resume_from
    elif args.resume:
        ckpt_path = os.path.join(args.checkpoint_dir, "best.pt")
    else:
        ckpt_path = None

    if ckpt_path and os.path.exists(ckpt_path):
        print(f"Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        if "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
        if "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
                # ensure state tensors are on the correct device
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
        val_loss = validate(model, val_loader, criterion, device, use_bf16=args.bf16)
        print(f"Epoch {epoch} Train Loss: {train_loss:.5f} Val Loss: {val_loss:.5f}")
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, val_loss])

        # Early stopping
        if val_loss < best_val:
            best_val = val_loss
            no_improve = 0
            ckpt = os.path.join(args.checkpoint_dir, "best.pt")
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val": best_val,
                    "no_improve": no_improve,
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
