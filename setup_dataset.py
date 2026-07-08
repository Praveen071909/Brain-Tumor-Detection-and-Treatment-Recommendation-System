import os
import nibabel as nib
import numpy as np

def create_case(case_name, root="dataset"):
    case_dir = os.path.join(root, case_name)
    os.makedirs(case_dir, exist_ok=True)
    
    # Flair
    data = np.random.rand(64, 64, 30).astype(np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), os.path.join(case_dir, f"{case_name}_flair.nii.gz"))
    
    # Seg
    seg = np.zeros((64, 64, 30), dtype=np.float32)
    seg[20:40, 20:40, 10:20] = 1
    nib.save(nib.Nifti1Image(seg, np.eye(4)), os.path.join(case_dir, f"{case_name}_seg.nii.gz"))
    print(f"Case {case_name} [64x64x30] created.")

if __name__ == "__main__":
    for i in range(1, 11):
        create_case(f"BraTS2021_{i:05d}")
