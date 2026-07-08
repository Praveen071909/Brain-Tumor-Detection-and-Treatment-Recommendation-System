import os
import time
import argparse
import random
import logging
from pathlib import Path

import h5py
import scipy.io
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# 1. DATASET
# -----------------------------------------------------------------------------

def get_bounding_box(mask_np):
    rows = np.any(mask_np, axis=1)
    cols = np.any(mask_np, axis=0)
    if not np.any(rows):
        return 0, mask_np.shape[0], 0, mask_np.shape[1]
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return rmin, rmax, cmin, cmax

class CroppedTumorDataset(Dataset):
    def __init__(self, file_list, img_size=128, augment=False):
        self.file_list = file_list
        self.img_size = img_size
        self.augment = augment

    def __len__(self): return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]
        image, mask, label = None, None, -1
        
        try:
            with h5py.File(path, 'r') as f:
                if 'cjdata' in f:
                    image = f['cjdata']['image'][:].T.astype(np.float32)
                    mask = f['cjdata']['tumorMask'][:].T.astype(np.float32)
                    label = int(f['cjdata']['label'][0, 0])
                else:
                    raise KeyError("No cjdata")
        except Exception:
            try:
                data = scipy.io.loadmat(path)
                image = data['cjdata'][0,0]['image'].astype(np.float32)
                mask = data['cjdata'][0,0]['tumorMask'].astype(np.float32)
                label = int(data['cjdata'][0,0]['label'][0][0])
            except Exception as e:
                # Return dummy data on failure to not crash batch
                image = np.zeros((256, 256), dtype=np.float32)
                mask = np.zeros((256, 256), dtype=np.float32)
                label = 1
                
        # Labels are 1 (Meningioma), 2 (Glioma), 3 (Pituitary)
        # Shift to 0-indexed for CrossEntropyLoss: 0, 1, 2
        label = label - 1 
        if label < 0 or label > 2:
            label = 0

        # Crop the image using the mask
        rmin, rmax, cmin, cmax = get_bounding_box(mask)
        # Add a little padding
        pad = 10
        rmin, rmax = max(0, rmin-pad), min(image.shape[0], rmax+pad)
        cmin, cmax = max(0, cmin-pad), min(image.shape[1], cmax+pad)
        
        cropped_img = image[rmin:rmax, cmin:cmax]
        
        # Resize to fixed size
        img_pil = Image.fromarray(cropped_img).resize((self.img_size, self.img_size), Image.BILINEAR)
        img_arr = np.array(img_pil, dtype=np.float32)
        
        # Normalize
        img_arr = (img_arr - img_arr.mean()) / (img_arr.std() + 1e-8)
        
        if self.augment:
            if random.random() > 0.5:
                img_arr = np.fliplr(img_arr).copy()
            if random.random() > 0.5:
                img_arr = np.flipud(img_arr).copy()

        tensor_img = torch.from_numpy(img_arr).unsqueeze(0).float()
        return tensor_img, label

# -----------------------------------------------------------------------------
# 2. MODEL
# -----------------------------------------------------------------------------

def build_classifier(num_classes=3):
    # Use ResNet18 as a fast, reliable base classifier
    model = models.resnet18(weights=None)
    # Modify first layer for 1-channel (grayscale) input
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # Modify last layer for 3 classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# -----------------------------------------------------------------------------
# 3. TRAINING LOOP
# -----------------------------------------------------------------------------

def train_classifier(data_dir, epochs=20, batch_size=16, lr=1e-4, num_workers=2, device_str=None):
    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    logger.info("============================================================")
    logger.info("  Expert Classifier Pipeline - Tumor Type Identification")
    logger.info("============================================================")
    logger.info(f"  Device: {device} | Epochs: {epochs} | Batch: {batch_size}")
    
    # 1. Load files
    root = Path(data_dir)
    mat_files = list(root.glob("*.mat"))
    mat_files = [f for f in mat_files if f.stem.isdigit()]
    
    if not mat_files:
        logger.error(f"No valid .mat files found in {data_dir}")
        return
        
    random.seed(42)
    random.shuffle(mat_files)
    
    split_idx = int(len(mat_files) * 0.8)
    train_files = mat_files[:split_idx]
    valid_files = mat_files[split_idx:]
    
    logger.info(f"  Dataset: {len(train_files)} train | {len(valid_files)} validation")
    
    train_ds = CroppedTumorDataset(train_files, augment=True)
    valid_ds = CroppedTumorDataset(valid_files, augment=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    # 2. Build model, optimizer, loss
    model = build_classifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    os.makedirs("model", exist_ok=True)
    save_path = "model/tumor_classifier_resnet.pth"
    
    # 3. Epochs
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"  Epoch {epoch:03d}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix(Loss=f"{loss.item():.4f}", Acc=f"{100.*correct/total:.1f}%")
            
        # Validation
        model.eval()
        valid_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for imgs, labels in valid_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                valid_loss += loss.item()
                
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        val_acc = 100. * val_correct / val_total
        print(f"  Valid: Loss={valid_loss/len(valid_loader):.4f} | Acc={val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            
    logger.info("============================================================")
    logger.info(f"  Classification Training Complete. Best Acc: {best_acc:.2f}%")
    logger.info(f"  Model saved to: {save_path}")
    logger.info("============================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="figshare_data", help="Path to .mat files")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of DL workers")
    parser.add_argument("--device", type=str, default=None, help="Device to force (cpu/cuda)")
    
    args = parser.parse_args()
    train_classifier(args.data_dir, args.epochs, args.batch_size, args.lr, args.num_workers, args.device)
