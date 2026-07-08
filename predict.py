import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import h5py
import nibabel as nib
import argparse
from pathlib import Path

from utils.unet_model import UNet

def load_image(file_path):
    """
    Unified Image Loader for NIfTI, MAT, and JPG/PNG.
    """
    ext = Path(file_path).suffix.lower()
    
    if ext in ('.gz', '.nii'):
        # NIfTI - get middle slice
        vol = nib.load(file_path).get_fdata(dtype=np.float32)
        return vol[:, :, vol.shape[2]//2]
        
    elif ext == '.mat':
        # Figshare MAT
        try:
            with h5py.File(file_path, 'r') as f:
                return f['cjdata']['image'][:].T.astype(np.float32)
        except Exception:
            import scipy.io
            return scipy.io.loadmat(file_path)['cjdata'][0,0]['image'].astype(np.float32)
            
    else:
        # Standard image
        return np.array(Image.open(file_path).convert('L'), dtype=np.float32)

def predict_brain_tumor(image_path, model_path="model/unet_brain_tumor_model.pth", threshold=0.3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Inference on: {device}")
    
    # 1. Load Model
    model = UNet(in_channels=1, out_channels=1).to(device)
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found.")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    # 2. Load & Pre-process Image
    img = load_image(image_path)
    img_resized = np.array(Image.fromarray(img).resize((256, 256), Image.BILINEAR))
    
    # Normalization (must match training Z-score)
    img_norm = (img_resized - img_resized.mean()) / (img_resized.std() + 1e-8)
    
    tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).float().to(device)
    
    # 3. Inference
    with torch.no_grad():
        prob_map = model(tensor).squeeze().cpu().numpy()
        pred_mask = (prob_map >= threshold).astype(np.uint8)

    # 4. Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    plt.suptitle(f"Deep Learning Diagnostic: {Path(image_path).name}", fontsize=16)
    
    axes[0].set_title("Original MRI (Resized)")
    axes[0].imshow(img_resized, cmap="gray")
    axes[0].axis('off')
    
    axes[1].set_title(f"Probability Map (Thr={threshold})")
    im = axes[1].imshow(prob_map, cmap="jet")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].axis('off')
    
    axes[2].set_title("Segmentation Overlay")
    axes[2].imshow(img_resized, cmap="gray")
    # Show mask with transparency
    masked = np.ma.masked_where(pred_mask == 0, pred_mask)
    axes[2].imshow(masked, cmap="Reds", alpha=0.6)
    axes[2].axis('off')
    
    plt.tight_layout()
    # Save result
    os.makedirs("results", exist_ok=True)
    save_name = f"results/pred_{Path(image_path).stem}.png"
    plt.savefig(save_name, dpi=300)
    print(f"Prediction result saved to {save_name}")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to input MRI file (.nii.gz, .mat, .jpg)")
    parser.add_argument("--model", type=str, default="model/unet_brain_tumor_model.pth", help="Path to trained .pth file")
    parser.add_argument("--threshold", type=float, default=0.3, help="Confidence threshold")
    
    args = parser.parse_args()
    predict_brain_tumor(args.image, args.model, args.threshold)
