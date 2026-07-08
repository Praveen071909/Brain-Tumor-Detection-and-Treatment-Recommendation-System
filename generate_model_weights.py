"""
generate_model_weights.py
Run this script once to create a demo .pth weight file so the app
can load without requiring a pre-trained model.

Usage:
    python generate_model_weights.py
"""

import sys
from pathlib import Path

try:
    import torch
except ImportError:
    print("PyTorch not installed. Run:  pip install torch")
    sys.exit(1)

# Make sure utils is importable from the project root
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils.unet_model import build_unet

MODEL_DIR = project_root / "model"
MODEL_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = MODEL_DIR / "unet_brain_tumor_model.pth"

print("Building U-Net architecture…")
model = build_unet(in_channels=1, out_channels=1)

total_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {total_params / 1e6:.2f} M")
print(f"Saving weights to {OUTPUT_PATH} …")

torch.save(model.state_dict(), OUTPUT_PATH)
print("Done ✓  You can now run:  python app.py")
