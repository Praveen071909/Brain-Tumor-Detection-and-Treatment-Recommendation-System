import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from pathlib import Path
import csv
import time

from unet_model import UNet
from dataset_loader import get_dataloaders

class DiceBCELoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceBCELoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        intersection = (inputs * targets).sum()                            
        dice_loss = 1 - (2.*intersection + smooth)/(inputs.sum() + targets.sum() + smooth)  
        BCE = nn.functional.binary_cross_entropy(inputs, targets, reduction='mean')
        Dice_BCE = BCE + dice_loss
        
        return Dice_BCE

def get_metrics(pred, target, threshold=0.5, smooth=1e-6):
    pred = (pred > threshold).float()
    target = (target > 0.5).float()
    
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()
    tn = ((1 - pred) * (1 - target)).sum()
    
    dice = (2. * tp + smooth) / (2. * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    
    return dice.item(), iou.item(), precision.item(), recall.item()

def train_model(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training using Device: {device}")
    
    # 1. Get DataLoaders
    train_dl, val_dl, test_dl = get_dataloaders(args.data_dir, batch_size=args.batch_size, img_size=args.img_size)
    
    # 2. Initialize Model, Loss, Optimizer
    model = UNet(in_channels=1, out_channels=1).to(device)
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 3. Training Loop
    best_val_dice = 0
    early_stop_counter = 0
    history = []
    
    os.makedirs("model", exist_ok=True)
    
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        train_metrics = np.zeros(4)
        
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs}")
        for images, masks in pbar:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            m = get_metrics(outputs.detach(), masks)
            train_metrics += np.array(m)
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Dice": f"{m[0]:.4f}"})
            
        train_loss /= len(train_dl)
        train_metrics /= len(train_dl)
        
        # Validation
        model.eval()
        val_loss = 0
        val_metrics = np.zeros(4)
        with torch.no_grad():
            for images, masks in val_dl:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                val_metrics += np.array(get_metrics(outputs, masks))
        
        val_loss /= len(val_dl)
        val_metrics /= len(val_dl)
        
        print(f"Epoch {epoch+1} Summary:")
        print(f"  Train - Loss: {train_loss:.4f}, Dice: {train_metrics[0]:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Dice: {val_metrics[0]:.4f}, IoU: {val_metrics[1]:.4f}")
        
        # Save history
        history.append([epoch+1, train_loss, train_metrics[0], val_loss, val_metrics[0]])
        
        # Checkpointing
        if val_metrics[0] > best_val_dice:
            best_val_dice = val_metrics[0]
            torch.save(model.state_dict(), "model/unet_brain_tumor_model.pth")
            print(f"  *** New Best Model Saved (Val Dice: {best_val_dice:.4f}) ***")
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            
        if early_stop_counter >= args.patience:
            print("Early stopping triggered.")
            break
            
    # Save training log
    with open("training_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train_Loss", "Train_Dice", "Val_Loss", "Val_Dice"])
        writer.writerows(history)
    
    print("Training Complete. Best Validation Dice:", best_val_dice)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset", help="Path to dataset")
    parser.add_argument("--img_size", type=int, default=256, help="Image resize size")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    
    args = parser.parse_args()
    train_model(args)
