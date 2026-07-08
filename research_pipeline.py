import os
import argparse
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
import h5py
import nibabel as nib
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from scipy.ndimage import gaussian_filter, map_coordinates
import matplotlib.pyplot as plt
import csv

# -----------------------------------------------------------------------------
# 1. MODEL ARCHITECTURE (Source of Truth)
# -----------------------------------------------------------------------------
from utils.unet_model import UNet

# -----------------------------------------------------------------------------
# 2. DATASET LOADER (Unified)
# -----------------------------------------------------------------------------

def elastic_transform(image, mask, alpha, sigma):
    shape = image.shape
    dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
    dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
    x, y = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
    indices = np.reshape(x+dx, (-1, 1)), np.reshape(y+dy, (-1, 1))
    dist_img = map_coordinates(image, indices, order=1).reshape(shape)
    dist_mask = map_coordinates(mask, indices, order=0).reshape(shape)
    return dist_img, dist_mask

class BrainTumorDataset(Dataset):
    def __init__(self, file_list, img_size=256, augment=False, dataset_type='mat'):
        self.file_list = file_list
        self.img_size = img_size
        self.augment = augment
        self.dataset_type = dataset_type

    def __len__(self): return len(self.file_list)

    def __getitem__(self, idx):
        if self.dataset_type == 'mat':
            path = self.file_list[idx]
            try:
                with h5py.File(path, 'r') as f:
                    if 'cjdata' in f:
                        image = f['cjdata']['image'][:].T.astype(np.float32)
                        mask = f['cjdata']['tumorMask'][:].T.astype(np.float32)
                    else:
                        raise KeyError(f"'cjdata' not found in {path}")
            except Exception:
                import scipy.io
                try:
                    data = scipy.io.loadmat(path)
                    if 'cjdata' in data:
                        image = data['cjdata'][0,0]['image'].astype(np.float32)
                        mask = data['cjdata'][0,0]['tumorMask'].astype(np.float32)
                    else:
                        raise KeyError(f"'cjdata' not found in {path}")
                except Exception as e:
                    print(f"  ❌ Error loading {path}: {e}")
                    # Return zero tensors as fallback to prevent crash, 
                    # but filtering should prevent this.
                    image = np.zeros((256, 256), dtype=np.float32)
                    mask = np.zeros((256, 256), dtype=np.float32)
        else:
            f_path, s_path, s_idx = self.file_list[idx]
            image = nib.load(f_path).get_fdata(dtype=np.float32)[:, :, s_idx]
            mask = (nib.load(s_path).get_fdata(dtype=np.float32)[:, :, s_idx] > 0).astype(np.float32)

        image = np.array(Image.fromarray(image).resize((self.img_size, self.img_size), Image.BILINEAR))
        mask = np.array(Image.fromarray(mask).resize((self.img_size, self.img_size), Image.NEAREST))
        image = (image - image.mean()) / (image.std() + 1e-8)

        if self.augment:
            if random.random() > 0.5: image, mask = np.fliplr(image).copy(), np.fliplr(mask).copy()
            if random.random() > 0.5: image, mask = np.flipud(image).copy(), np.flipud(mask).copy()
            if random.random() > 0.5: k = random.randint(1, 3); image, mask = np.rot90(image, k).copy(), np.rot90(mask, k).copy()
            if random.random() > 0.7: image, mask = elastic_transform(image, mask, alpha=self.img_size*2, sigma=self.img_size*0.08)

        return torch.from_numpy(image).unsqueeze(0).float(), torch.from_numpy(mask).unsqueeze(0).float()

# -----------------------------------------------------------------------------
# 3. TRAINING ENGINE
# -----------------------------------------------------------------------------

def calculate_metrics(pred, target, threshold=0.5):
    pred = (pred > threshold).float()
    tp = (pred * target).sum().item()
    fp = (pred * (1-target)).sum().item()
    fn = ((1-pred) * target).sum().item()
    smooth = 1e-6
    dice = (2.*tp + smooth) / (2.*tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    return dice, iou

def train_pipeline(data_dir, epochs=100, batch_size=8, img_size=256, lr=1e-4, features=None, num_workers=2, subset=None, device_str=None):
    if features is None:
        features = [64, 128, 256, 512]
        
    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Safe batch size for 4GB VRAM if using GPU
    if device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory / 1e9 < 4.5:
        if batch_size > 4:
            print(f"  ⚠ VRAM Warning: Reducing batch_size to 4 for {torch.cuda.get_device_name(0)}")
            batch_size = 4
    print(f"\n{'='*60}")
    print(f"  Expert Research Pipeline – Brain Tumor Segmentation")
    print(f"{'='*60}")
    print(f"  Device: {device}")
    print(f"  Model Width: {features}")
    print(f"  Epochs: {epochs} | Batch Size: {batch_size} | Workers: {num_workers}")
    
    root = Path(data_dir)
    mat_files = list(root.glob("*.mat")) or list(root.glob("data/*.mat"))
    
    # Filter out metadata files like 'cvind.mat'
    mat_files = [f for f in mat_files if f.name.replace('.mat', '').isdigit()]
    
    if mat_files:
        if subset:
            random.shuffle(mat_files)
            mat_files = mat_files[:subset]
            print(f"  Subset enabled: using {len(mat_files)} files")
        
        print(f"  Detected: Figshare dataset ({len(mat_files)} files)")
        train_f, temp_f = train_test_split(mat_files, test_size=0.2, random_state=42)
        val_f, test_f = train_test_split(temp_f, test_size=0.5, random_state=42)
        train_ds = BrainTumorDataset(train_f, img_size=img_size, augment=True, dataset_type='mat')
        val_ds = BrainTumorDataset(val_f, img_size=img_size, dataset_type='mat')
    else:
        print("  Detected: BraTS dataset volume structure")
        cases = [d for d in root.iterdir() if d.is_dir()]
        all_slices = []
        for c in tqdm(cases, desc="  Parsing volumes", leave=False):
            f = list(c.glob("*flair.nii.gz"))
            s = list(c.glob("*seg.nii.gz"))
            if f and s:
                try:
                    seg_vol = nib.load(s[0]).get_fdata(dtype=np.float32)
                    for i in range(seg_vol.shape[2]):
                        if (seg_vol[:,:,i] > 0).mean() >= 0.005:
                            all_slices.append((f[0], s[0], i))
                except Exception: continue
        
        if not all_slices:
            print("  Error: No valid data found.")
            return

        train_f, temp_f = train_test_split(all_slices, test_size=0.2, random_state=42)
        val_f, test_f = train_test_split(temp_f, test_size=0.5, random_state=42)
        train_ds = BrainTumorDataset(train_f, img_size=img_size, augment=True, dataset_type='nii')
        val_ds = BrainTumorDataset(val_f, img_size=img_size, dataset_type='nii')

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                               num_workers=num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, 
                             num_workers=num_workers, pin_memory=(device.type == "cuda"))
    
    model = UNet(features=features).to(device)
    # Check if we can resume/initialized from previous weights
    best_model_path = "model/unet_brain_tumor_model.pth"
    os.makedirs("model", exist_ok=True)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_dice = 0
    patience = 12
    no_improve = 0
    history = []

    for epoch in range(epochs):
        model.train()
        t_loss = 0
        pbar = tqdm(train_loader, desc=f"  Epoch {epoch+1:03d}")
        for imgs, masks in pbar:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
        model.eval()
        v_dice, v_iou = 0, 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)
                d, i = calculate_metrics(outputs, masks)
                v_dice += d; v_iou += i
        
        v_dice /= len(val_loader)
        v_iou /= len(val_loader)
        print(f"  Valid: Dice={v_dice:.4f} | IoU={v_iou:.4f}")
        
        history.append({"epoch": epoch+1, "loss": t_loss/len(train_loader), "dice": v_dice, "iou": v_iou})
        
        if v_dice > best_dice:
            best_dice = v_dice
            torch.save(model.state_dict(), best_model_path)
            print("  --- Best Model Saved! ---")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print("  Early stopping triggered."); break
    
    # Save training history
    with open("training_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "dice", "iou"])
        writer.writeheader()
        writer.writerows(history)
    
    print(f"\n{'='*60}")
    print(f"  Training Complete. Best Dice: {best_dice:.4f}")
    print(f"  Model saved to: {best_model_path}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset", help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--img_size", type=int, default=256, help="Image size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--subset", type=int, default=None, help="Train on a subset of data")
    parser.add_argument("--width", type=str, default="64,128,256,512", help="Feature list (comma separated)")
    parser.add_argument("--device", type=str, default=None, help="Force device (cuda or cpu)")
    
    args = parser.parse_args()
    features = [int(x) for x in args.width.split(",")]
    
    train_pipeline(args.data_dir, args.epochs, args.batch_size, args.img_size, args.lr, 
                   features=features, num_workers=args.num_workers, subset=args.subset, device_str=args.device)
