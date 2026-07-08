import torch
import numpy as np
from PIL import Image
import h5py
import matplotlib.pyplot as plt
import os
from utils.unet_model import build_unet
from pathlib import Path

# Load Model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = build_unet(in_channels=1, out_channels=1).to(device)
state = torch.load("model/unet_brain_tumor_model.pth", map_location=device, weights_only=False)
model.load_state_dict(state)
model.eval()

# Helper to predict
def predict(tensor):
    with torch.no_grad():
        prob = model(tensor.to(device)).cpu().numpy()[0,0]
    return prob

def main():
    mat_path = "figshare_data/1.mat"
    
    # --- TRAINING preprocessing ---
    with h5py.File(mat_path, 'r') as f:
        img_mat = f['cjdata']['image'][:].T.astype(np.float32)
    
    img_train = np.array(Image.fromarray(img_mat).resize((256, 256), Image.BILINEAR))
    img_train = (img_train - img_train.mean()) / (img_train.std() + 1e-8)
    tensor_train = torch.from_numpy(img_train).unsqueeze(0).unsqueeze(0).float()
    prob_train = predict(tensor_train)
    
    # --- UI preprocessing (on the generated PNG) ---
    png_path = "test_images/test_scan_1_meningioma.png" # Assuming 1.mat generates this
    
    pil_img = Image.open(png_path).convert("L")
    pil_resized = pil_img.resize((256, 256), Image.LANCZOS)
    img_arr = np.array(pil_resized, dtype=np.float32)

    # 1.1 Match Training Normalization (Percentile Clipping + Z-score)
    p1, p99 = np.percentile(img_arr, [1, 99])
    img_clipped = np.clip(img_arr, p1, p99)
    std = img_clipped.std() + 1e-8
    img_ui = (img_clipped - img_clipped.mean()) / std
    
    tensor_ui = torch.from_numpy(img_ui).unsqueeze(0).unsqueeze(0).float()
    prob_ui = predict(tensor_ui)
    
    print(f"Train vs UI preprocessing:")
    print(f"Max train prob: {prob_train.max():.4f}, Mean train prob: {prob_train.mean():.4f}")
    print(f"Max UI prob: {prob_ui.max():.4f}, Mean UI prob: {prob_ui.mean():.4f}")
    print(f"Abs Diff max: {np.abs(prob_train - prob_ui).max():.4f}")

if __name__ == "__main__":
    main()
