import os
import h5py
import scipy.io
import numpy as np
from PIL import Image
from pathlib import Path

def convert_mat_to_png(input_dir="figshare_data", output_dir="test_images", num_images=5):
    """
    Extracts MRI images from Figshare .mat files and saves them as .png
    so they can be uploaded to the web dashboard.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    mat_files = list(Path(input_dir).glob("*.mat"))
    # Filter for numbered files
    mat_files = [f for f in mat_files if f.stem.isdigit()]
    
    if not mat_files:
        print("No .mat files found.")
        return

    # Sort numerically to get consistent files
    mat_files.sort(key=lambda x: int(x.stem))
    
    count = 0
    for path in mat_files:
        if count >= num_images:
            break
            
        try:
            # Try loading with h5py (Figshare v7.3 mats usually use this)
            with h5py.File(path, 'r') as f:
                if 'cjdata' in f:
                    image_data = f['cjdata']['image'][:].T.astype(np.float32)
                    tumor_label = int(f['cjdata']['label'][0, 0])
                else:
                    raise KeyError("No cjdata")
        except Exception:
            # Fallback to scipy
            try:
                data = scipy.io.loadmat(path)
                image_data = data['cjdata'][0,0]['image'].astype(np.float32)
                tumor_label = int(data['cjdata'][0,0]['label'][0][0])
            except Exception as e:
                print(f"Failed to read {path.name}: {e}")
                continue

        # Normalize to 0-255 for PNG
        image_data = image_data - np.min(image_data)
        if np.max(image_data) != 0:
            image_data = image_data / np.max(image_data)
        image_data = (image_data * 255).astype(np.uint8)

        # Create Image
        img = Image.fromarray(image_data)
        
        # Tumor types: 1: meningioma, 2: glioma, 3: pituitary
        labels = {1: "meningioma", 2: "glioma", 3: "pituitary"}
        label_name = labels.get(tumor_label, "unknown")
        
        out_name = f"test_scan_{path.stem}_{label_name}.png"
        out_path = os.path.join(output_dir, out_name)
        
        img.save(out_path)
        print(f"Saved: {out_path}")
        count += 1
        
    print(f"\nSuccessfully generated {count} test images in the '{output_dir}' folder.")

if __name__ == "__main__":
    # Generate 10 sample images for testing
    convert_mat_to_png(num_images=10)
