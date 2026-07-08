import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from scipy.ndimage import gaussian_filter, map_coordinates
import h5py
import nibabel as nib

def elastic_transform(image, mask, alpha, sigma):
    """
    Apply elastic transformation to an image and its mask.
    """
    shape = image.shape
    dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
    dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
    x, y = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
    indices = np.reshape(x+dx, (-1, 1)), np.reshape(y+dy, (-1, 1))
    dist_img = map_coordinates(image, indices, order=1).reshape(shape)
    dist_mask = map_coordinates(mask, indices, order=0).reshape(shape)
    return dist_img, dist_mask

class BrainTumorDataset(Dataset):
    """
    Unified Dataset for Brain Tumor Segmentation.
    Supports:
    1. .mat files (Figshare/Cheng et al. dataset)
    2. .nii.gz folders (BraTS dataset)
    """
    def __init__(self, file_list, img_size=256, augment=False, dataset_type='mat'):
        self.file_list = file_list
        self.img_size = img_size
        self.augment = augment
        self.dataset_type = dataset_type

    def __len__(self):
        return len(self.file_list)

    def _preprocess(self, image, mask):
        # Resize
        image = np.array(Image.fromarray(image).resize((self.img_size, self.img_size), Image.BILINEAR))
        mask = np.array(Image.fromarray(mask).resize((self.img_size, self.img_size), Image.NEAREST))
        
        # Normalize (Z-score)
        image = (image - image.mean()) / (image.std() + 1e-8)
        
        # Augment
        if self.augment:
            if random.random() > 0.5:
                image, mask = np.fliplr(image).copy(), np.fliplr(mask).copy()
            if random.random() > 0.5:
                image, mask = np.flipud(image).copy(), np.flipud(mask).copy()
            if random.random() > 0.5:
                k = random.randint(1, 3)
                image, mask = np.rot90(image, k).copy(), np.rot90(mask, k).copy()
            if random.random() > 0.7:
                image, mask = elastic_transform(image, mask, alpha=self.img_size*1.5, sigma=self.img_size*0.07)
            # Gaussian Noise
            if random.random() > 0.8:
                image = image + np.random.normal(0, 0.05, image.shape)
        
        return image, mask

    def __getitem__(self, idx):
        if self.dataset_type == 'mat':
            path = self.file_list[idx]
            try:
                with h5py.File(path, 'r') as f:
                    # MATLAB saves as (W, H), we transpose to (H, W)
                    image = f['cjdata']['image'][:].T.astype(np.float32)
                    mask = f['cjdata']['tumorMask'][:].T.astype(np.float32)
            except Exception:
                # Fallback for old MAT files
                import scipy.io
                data = scipy.io.loadmat(path)
                image = data['cjdata'][0,0]['image'].astype(np.float32)
                mask = data['cjdata'][0,0]['tumorMask'].astype(np.float32)
        
        elif self.dataset_type == 'nii':
            # file_list is [(flair_path, seg_path, slice_idx), ...]
            f_path, s_path, s_idx = self.file_list[idx]
            image = nib.load(f_path).get_fdata(dtype=np.float32)[:, :, s_idx]
            mask = (nib.load(s_path).get_fdata(dtype=np.float32)[:, :, s_idx] > 0).astype(np.float32)
        
        else:
            raise ValueError("Unsupported dataset type")

        image, mask = self._preprocess(image, mask)
        
        # Convert to Tensor (C, H, W)
        image_t = torch.from_numpy(image).unsqueeze(0).float()
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()
        
        return image_t, mask_t

def get_dataloaders(dataset_path, batch_size=8, img_size=256):
    root = Path(dataset_path)
    
    # 1. Check for MAT files (Figshare)
    mat_files = list(root.glob("*.mat"))
    if not mat_files:
        # Check subfolder 'data' as in the zip
        mat_files = list(root.glob("data/*.mat"))
    
    if mat_files:
        print(f"Detected Figshare dataset (.mat) with {len(mat_files)} files.")
        train_files, temp_files = train_test_split(mat_files, test_size=0.2, random_state=42)
        val_files, test_files = train_test_split(temp_files, test_size=0.5, random_state=42)
        
        train_ds = BrainTumorDataset(train_files, img_size=img_size, augment=True, dataset_type='mat')
        val_ds = BrainTumorDataset(val_files, img_size=img_size, augment=False, dataset_type='mat')
        test_ds = BrainTumorDataset(test_files, img_size=img_size, augment=False, dataset_type='mat')
    
    # 2. Check for NIfTI folders (BraTS)
    else:
        cases = [d for d in root.iterdir() if d.is_dir()]
        if not cases:
            raise RuntimeError(f"No valid dataset found in {dataset_path}")
            
        print(f"Detected BraTS-like dataset folder structure with {len(cases)} cases.")
        flair_paths = [list(c.glob("*flair.nii.gz"))[0] for c in cases if list(c.glob("*flair.nii.gz"))]
        seg_paths = [list(c.glob("*seg.nii.gz"))[0] for c in cases if list(c.glob("*seg.nii.gz"))]
        
        if not flair_paths or not seg_paths:
            raise RuntimeError("Could not find flair and seg NIfTI files in patient folders.")
            
        # Extract slices from volumes
        all_slices = []
        print("Extracting valid slices (tumor > 0.5% area)...")
        for f, s in zip(flair_paths, seg_paths):
            seg_vol = nib.load(s).get_fdata(dtype=np.float32)
            for i in range(seg_vol.shape[2]):
                if (seg_vol[:, :, i] > 0).mean() >= 0.005:
                    all_slices.append((f, s, i))
        
        train_sl, temp_sl = train_test_split(all_slices, test_size=0.2, random_state=42)
        val_sl, test_sl = train_test_split(temp_sl, test_size=0.5, random_state=42)
        
        train_ds = BrainTumorDataset(train_sl, img_size=img_size, augment=True, dataset_type='nii')
        val_ds = BrainTumorDataset(val_sl, img_size=img_size, augment=False, dataset_type='nii')
        test_ds = BrainTumorDataset(test_sl, img_size=img_size, augment=False, dataset_type='nii')

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False)
    
    return train_dl, val_dl, test_dl
