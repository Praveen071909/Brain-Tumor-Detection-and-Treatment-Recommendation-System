"""
train_brats.py – U-Net Training on BraTS 2021 Dataset
======================================================

BraTS 2021 download:
  https://www.synapse.org/#!Synapse:syn25829067/wiki/610863
  (free registration required; then download Task1 folder)

Expected folder layout after extraction:
  brats_data/
    BraTS2021_Training_Data/
      BraTS2021_00000/
        BraTS2021_00000_flair.nii.gz
        BraTS2021_00000_t1ce.nii.gz
        BraTS2021_00000_seg.nii.gz
        ...
      BraTS2021_00001/
        ...

Usage:
  python train_brats.py --data_dir brats_data/BraTS2021_Training_Data --epochs 50

Outputs:
  model/unet_brain_tumor_model.pth  ← best model (saved when val Dice improves)
  training_log.csv                  ← epoch-by-epoch metrics
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

# ── Optional heavy imports (guard for better error messages) ─────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader, random_split
except ImportError:
    sys.exit("PyTorch not found. Install: pip install torch torchvision")

try:
    import nibabel as nib
except ImportError:
    sys.exit("nibabel not found. Install: pip install nibabel")

try:
    from tqdm import tqdm
except ImportError:
    # Fallback: plain print
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        desc = kwargs.get("desc", "")
        total = kwargs.get("total", None)
        for i, item in enumerate(iterable):
            if total:
                print(f"\r{desc} [{i+1}/{total}]", end="", flush=True)
            yield item
        print()

# ── Project imports ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))
from utils.unet_model import build_unet  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
IMG_SIZE     = 256          # spatial size after resize
SLICE_AXIS   = 2            # axial slices (dim 2 of BraTS volumes)
MIN_TUMOR_RATIO = 0.005     # skip slices where tumor < 0.5% of pixels
SEED         = 42


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class BraTSSliceDataset(Dataset):
    """
    2-D slice dataset extracted from BraTS 3-D NIfTI volumes.

    Input  → FLAIR modality slice (1 × H × W)
    Target → binary mask (1 × H × W): all tumor labels merged to 1
             BraTS labels: 1=NCR/NET, 2=edema, 4=enhancing tumor
    """

    def __init__(
        self,
        data_dir: str | Path,
        mode: str = "train",          # "train" | "val"
        val_split: float = 0.15,
        img_size: int = IMG_SIZE,
        min_tumor_ratio: float = MIN_TUMOR_RATIO,
        augment: bool = True,
        seed: int = SEED,
    ):
        self.img_size = img_size
        self.augment  = augment and (mode == "train")
        self.slices: list[tuple[Path, Path, int]] = []   # (flair_path, seg_path, slice_idx)

        data_dir = Path(data_dir)
        cases = sorted(p for p in data_dir.iterdir() if p.is_dir())

        if not cases:
            raise ValueError(f"No case directories found in {data_dir}")

        rng = random.Random(seed)
        rng.shuffle(cases)
        n_val = max(1, int(len(cases) * val_split))
        val_cases  = set(c.name for c in cases[:n_val])
        train_cases = set(c.name for c in cases[n_val:])
        target_cases = train_cases if mode == "train" else val_cases

        print(f"[BraTS] {mode}: scanning {len(target_cases)} cases…")
        for case_dir in tqdm(cases, desc=f"  {mode} scan", total=len(cases)):
            if case_dir.name not in target_cases:
                continue
            flair = _find_modality(case_dir, "flair")
            seg   = _find_modality(case_dir, "seg")
            if flair is None or seg is None:
                continue

            # Load segmentation to find valid slices (avoid loading flair twice)
            try:
                seg_vol = nib.load(seg).get_fdata(dtype=np.float32)
            except Exception as e:
                print(f"  ⚠ Skipping {case_dir.name}: {e}")
                continue

            n_slices = seg_vol.shape[SLICE_AXIS]
            for s_idx in range(n_slices):
                seg_slice = _get_slice(seg_vol, s_idx)
                mask = (seg_slice > 0).astype(np.float32)
                if mask.mean() >= min_tumor_ratio:
                    self.slices.append((flair, seg, s_idx))

        print(f"[BraTS] {mode}: {len(self.slices)} tumor-containing slices")
        if not self.slices:
            raise RuntimeError(
                f"No valid slices found in {data_dir}. "
                "Check your data path and folder structure."
            )

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, idx: int):
        flair_path, seg_path, s_idx = self.slices[idx]

        flair_vol = nib.load(flair_path).get_fdata(dtype=np.float32)
        seg_vol   = nib.load(seg_path).get_fdata(dtype=np.float32)

        img   = _get_slice(flair_vol, s_idx)
        seg_s = _get_slice(seg_vol,   s_idx)

        # Resize to target size
        img   = _resize_arr(img,   self.img_size)
        seg_s = _resize_arr(seg_s, self.img_size)

        # Normalise image
        img = _normalise(img)

        # Binary mask: any tumor label → 1
        mask = (seg_s > 0).astype(np.float32)

        # Augmentation
        if self.augment:
            img, mask = _augment(img, mask)

        img_t  = torch.from_numpy(img ).unsqueeze(0)   # (1, H, W)
        mask_t = torch.from_numpy(mask).unsqueeze(0)   # (1, H, W)
        return img_t, mask_t


# ─────────────────────────────────────────────────────────────────────────────
# Loss
# ─────────────────────────────────────────────────────────────────────────────

class DiceBCELoss(nn.Module):
    """Combined Dice + Binary Cross-Entropy loss for segmentation."""

    def __init__(self, dice_weight: float = 0.6, bce_weight: float = 0.4, smooth: float = 1.0):
        super().__init__()
        self.dice_w = dice_weight
        self.bce_w  = bce_weight
        self.smooth  = smooth
        self.bce = nn.BCELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Dice
        pred_flat   = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        dice_loss = 1 - (2 * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )
        bce_loss = self.bce(pred, target)
        return self.dice_w * dice_loss + self.bce_w * bce_loss


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, smooth: float = 1.0) -> float:
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    return float((2 * intersection + smooth) / (pred_bin.sum() + target.sum() + smooth))


def iou_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, smooth: float = 1.0) -> float:
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - intersection
    return float((intersection + smooth) / (union + smooth))


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*55}")
    print(f"  NeuroScan AI – U-Net Training on BraTS 2021")
    print(f"{'='*55}")
    print(f"  Device : {device}")
    print(f"  Epochs : {args.epochs}")
    print(f"  Batch  : {args.batch_size}")
    print(f"  LR     : {args.lr}")
    print(f"  Data   : {args.data_dir}")
    print(f"{'='*55}\n")

    # ── Datasets ─────────────────────────────────────────────────────────────
    train_ds = BraTSSliceDataset(args.data_dir, mode="train", val_split=args.val_split, augment=True)
    val_ds   = BraTSSliceDataset(args.data_dir, mode="val",   val_split=args.val_split, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_unet(in_channels=1, out_channels=1).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params/1e6:.2f} M\n")

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    criterion  = DiceBCELoss()
    optimizer  = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Output paths ──────────────────────────────────────────────────────────
    model_dir = PROJECT_ROOT / "model"
    model_dir.mkdir(exist_ok=True)
    save_path  = model_dir / "unet_brain_tumor_model.pth"
    log_path   = PROJECT_ROOT / "training_log.csv"

    best_val_dice = 0.0
    log_rows: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss = train_dice = 0.0
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs} [train]", leave=False):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss  = criterion(preds, masks)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            train_dice += dice_coefficient(preds.detach(), masks)

        train_loss /= len(train_loader)
        train_dice /= len(train_loader)

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss = val_dice = val_iou = 0.0
        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch:03d}/{args.epochs} [val]  ", leave=False):
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs)
                loss  = criterion(preds, masks)
                val_loss += loss.item()
                val_dice += dice_coefficient(preds, masks)
                val_iou  += iou_score(preds, masks)

        val_loss /= len(val_loader)
        val_dice /= len(val_loader)
        val_iou  /= len(val_loader)

        scheduler.step()
        elapsed = time.time() - t0

        # ── Save best ─────────────────────────────────────────────────────────
        improved = val_dice > best_val_dice
        if improved:
            best_val_dice = val_dice
            torch.save(model.state_dict(), save_path)
            saved_mark = " ✅ SAVED"
        else:
            saved_mark = ""

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f}  Dice: {train_dice:.4f} | "
            f"Val Loss: {val_loss:.4f}  Dice: {val_dice:.4f}  IoU: {val_iou:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e} | "
            f"{elapsed:.0f}s{saved_mark}"
        )

        log_rows.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_dice": round(train_dice, 5),
            "val_loss": round(val_loss, 5),
            "val_dice": round(val_dice, 5),
            "val_iou": round(val_iou, 5),
            "lr": round(scheduler.get_last_lr()[0], 8),
        })

    # ── Save log ──────────────────────────────────────────────────────────────
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\n{'='*55}")
    print(f"  Training complete!")
    print(f"  Best Val Dice : {best_val_dice:.4f}")
    print(f"  Model saved   : {save_path}")
    print(f"  Training log  : {log_path}")
    print(f"{'='*55}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _find_modality(case_dir: Path, modality: str) -> Path | None:
    for f in case_dir.iterdir():
        if modality in f.name.lower() and f.suffix in (".gz", ".nii"):
            return f
    return None


def _get_slice(vol: np.ndarray, idx: int) -> np.ndarray:
    """Extract 2-D axial slice along SLICE_AXIS."""
    if SLICE_AXIS == 0:
        return vol[idx, :, :]
    if SLICE_AXIS == 1:
        return vol[:, idx, :]
    return vol[:, :, idx]


def _resize_arr(arr: np.ndarray, size: int) -> np.ndarray:
    """Resize 2-D array to (size, size) using PIL."""
    from PIL import Image
    pil = Image.fromarray(arr)
    pil = pil.resize((size, size), Image.BILINEAR)
    return np.array(pil, dtype=np.float32)


def _normalise(img: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance normalisation (clip outliers first)."""
    p1, p99 = np.percentile(img, [1, 99])
    img = np.clip(img, p1, p99)
    std = img.std() + 1e-8
    return ((img - img.mean()) / std).astype(np.float32)


def _augment(img: np.ndarray, mask: np.ndarray):
    """Simple random augmentations: flip, 90° rotate."""
    if random.random() > 0.5:
        img  = np.fliplr(img).copy()
        mask = np.fliplr(mask).copy()
    if random.random() > 0.5:
        img  = np.flipud(img).copy()
        mask = np.flipud(mask).copy()
    k = random.randint(0, 3)
    img  = np.rot90(img,  k).copy()
    mask = np.rot90(mask, k).copy()
    return img, mask


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train U-Net on BraTS 2021 for brain tumor segmentation"
    )
    p.add_argument("--data_dir",    type=str,   required=True,
                   help="Path to BraTS2021_Training_Data directory")
    p.add_argument("--epochs",      type=int,   default=50,
                   help="Number of training epochs (default: 50)")
    p.add_argument("--batch_size",  type=int,   default=4,
                   help="Batch size (default: 4)")
    p.add_argument("--lr",          type=float, default=1e-4,
                   help="Initial learning rate (default: 1e-4)")
    p.add_argument("--val_split",   type=float, default=0.15,
                   help="Fraction of cases for validation (default: 0.15)")
    p.add_argument("--num_workers", type=int,   default=0,
                   help="DataLoader workers (default: 0, safe on Windows)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
