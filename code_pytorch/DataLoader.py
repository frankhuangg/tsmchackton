"""
PyTorch DataLoader for Light and Normals Estimation
Equivalent to TensorFlow DataLoader.py but using PyTorch datasets
"""
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
import re
import numpy as np
import pandas as pd
from pathlib import Path


class LightEstimationDataset(Dataset):
    """
    Dataset for light direction estimation
    Equivalent to TF Data_loader class
    """
    
    def __init__(self, imgs_path, gt_path=None, img_size=(256, 144), 
                 apply_augmentation=False, is_test=False):
        """
        Args:
            imgs_path: Path to image directory
            gt_path: Path to ground truth CSV file (light.csv)
            img_size: Target image size (width, height)
            apply_augmentation: Whether to apply data augmentation
            is_test: If True, don't shuffle images
        """
        self.imgs_path = imgs_path
        self.gt_path = gt_path
        self.img_size = img_size
        self.apply_augmentation = apply_augmentation
        self.is_test = is_test
        
        # Find all images
        regex_img = r".*\.(png|jpg|jpeg)$"
        all_files = os.listdir(imgs_path)
        self.list_imgs = [f for f in all_files if re.search(regex_img, f, re.IGNORECASE)]
        
        # Shuffle list if not in test mode (matching TF behavior)
        if not self.is_test:
            import random
            random.seed(100)
            random.shuffle(self.list_imgs)
        
        print(f"Found {len(self.list_imgs)} images in {imgs_path}")
        
        # Load ground truth if provided
        self.gt = None
        if gt_path and os.path.exists(gt_path):
            self._load_ground_truth(gt_path)
            
        # Define transforms
        self._setup_transforms()
        
    def _load_ground_truth(self, gt_path):
        """Load ground truth from CSV file"""
        self.gt = {}
        
        with open(gt_path, 'r') as f:
            lines = f.readlines()
            
        for line in lines:
            # Handle different separators
            tokens = line.strip().replace(',', '.').split(';')
            if len(tokens) >= 4:
                name = tokens[0]
                try:
                    Lx = float(tokens[1])
                    Ly = float(tokens[2])
                    Lz = float(tokens[3])
                    
                    # CRITICAL FIX: 必須翻轉！
                    # 因為物理層有 ReLU，如果向量是負的(From Light)，內積全是負的，ReLU後全是0
                    # 物理 Loss 會直接死掉，梯度無法傳回 Light Network
                    # CSV 格式: From Light (光线入射方向，负值)
                    # 物理需要: To Light (指向光源方向，正值)
                    light_vector = np.array([Lx, Ly, Lz], dtype=np.float32)
                    light_vector = -1.0 * light_vector  # 翻轉！
                    
                    self.gt[name] = light_vector
                except ValueError:
                    continue
                    
        print(f"Loaded ground truth for {len(self.gt)} images")
    
    def __len__(self):
        """Return the number of samples"""
        return len(self.list_imgs)
        
    def _setup_transforms(self):
        """
        Setup basic image transformations (resize only)
        Augmentation and normalization are applied in __getitem__
        to match TF ImageDataGenerator behavior
        """
        # 完全還原 TF 實作：只做 resize 和 rescale (ToTensor)
        # samplewise normalization 在 __getitem__ 中手動應用
        self.base_transform = transforms.Compose([
            transforms.Resize(self.img_size[::-1]),  # PIL uses (h, w)
            transforms.ToTensor(),  # Converts to [0, 1] and changes to (C, H, W)
        ])
        
    def _apply_samplewise_normalization(self, tensor):
        """
        Apply samplewise normalization matching TF ImageDataGenerator.standardize():
        1. Tensor is already in [0,1] from ToTensor() (matching rescale=1./255)
        2. samplewise_center: subtract mean of the tensor
        3. samplewise_std_normalization: divide by std of the tensor
        
        Args:
            tensor: (C, H, W) in range [0, 1]
        Returns:
            normalized tensor
        """
        # Calculate mean and std across all dimensions
        mean = tensor.mean()
        std = tensor.std()
        
        # Standardize: (x - mean) / std
        if std > 0:
            normalized = (tensor - mean) / std
        else:
            normalized = tensor - mean
            
        return normalized
    
    def __getitem__(self, idx):
        """
        Get one sample from the dataset
        Matching TF DataLoader behavior
        
        Returns:
            dict with keys:
                - 'image': RGB image tensor (3, H, W) - samplewise normalized
                - 'light': Light direction vector (3,)
                - 'luminance': Ground truth luminance/brightness image (1, H, W)
                - 'filename': Image filename
        """
        img_name = self.list_imgs[idx]
        img_path = os.path.join(self.imgs_path, img_name)
        
        # Load image as PIL Image
        pil_image = Image.open(img_path).convert('RGB')
        
        # Extract HSV V channel (brightness/luminance) - matching TF behavior
        hsv_image = pil_image.convert('HSV')
        hsv_array = np.array(hsv_image, dtype=np.float32)
        luminance_np = hsv_array[..., -1]  # V channel
        
        # Decide on horizontal flip (for augmentation)
        do_flip = self.apply_augmentation and (torch.rand(1).item() < 0.5)
        
        # Apply base transform (resize + toTensor)
        image = self.base_transform(pil_image)
        luminance = torch.from_numpy(luminance_np).unsqueeze(0).float() / 255.0  # Normalize to [0,1]
        
        # Resize luminance to match image size
        if luminance.shape[1:] != (self.img_size[1], self.img_size[0]):
            luminance = torch.nn.functional.interpolate(
                luminance.unsqueeze(0), 
                size=(self.img_size[1], self.img_size[0]), 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0)
        
        # Apply horizontal flip if needed
        if do_flip:
            image = torch.flip(image, dims=[2])  # Flip width dimension
            luminance = torch.flip(luminance, dims=[2])
        
        # 應用 samplewise normalization 到 IMAGE
        # TF: data_manipulator.standardize(x_i)
        # 效果：每張圖片獨立做 (x - mean) / std，讓 mean≈0, std≈1
        image = self._apply_samplewise_normalization(image)
        
        # ⚠️ LUMINANCE 不做 normalize！
        # 原因：luminance 是物理 target，必須保持 [0,1] 範圍
        # 如果 normalize，MSE loss 會計算錯誤（predicted 是 [0,1]，GT 變成 [-3,+3]）
        # 雖然 TF 代碼也對 luminance 做了 standardize，但這可能是個 bug
        # luminance = self._apply_samplewise_normalization(luminance)  # 不做！
        
        # Prepare output
        sample = {
            'image': image,
            'luminance': luminance,
            'filename': img_name
        }
        
        # Add ground truth light direction if available
        if self.gt is not None and img_name in self.gt:
            light = self.gt[img_name].copy()  # [Lx, Ly, Lz]
            
            # If image was horizontally flipped, negate Lx
            # Matching TF code: if params_img_transf['flip_horizontal']: Lx = -Lx
            if do_flip:
                light[0] = -light[0]
            
            sample['light'] = torch.from_numpy(light).float()
        else:
            # Dummy label if no GT
            sample['light'] = torch.zeros(3, dtype=torch.float32)
            
        return sample


def create_data_loaders(dataset_path, batch_size=8, num_workers=4, 
                        img_size=(256, 144), dataset_source="SynthStreet",
                        apply_augmentation=True):
    """
    Create train, validation, and test dataloaders
    
    Args:
        dataset_path: Base path to dataset
        batch_size: Batch size for training
        num_workers: Number of worker processes
        img_size: Image size (width, height)
        dataset_source: Dataset name (for finding light.csv)
        apply_augmentation: Whether to apply data augmentation for training (default: True)
        
    Returns:
        dict with train_loader, val_loader, test_loader
    """
    gt_path = os.path.join(dataset_path, "light.csv")
    
    train_path = os.path.join(dataset_path, "train")
    val_path = os.path.join(dataset_path, "val")
    test_path = os.path.join(dataset_path, "test")
    
    # Check if split directories exist
    has_splits = all([os.path.exists(p) for p in [train_path, val_path, test_path]])
    
    if has_splits:
        print(f"Found train/val/test split directories (augmentation={apply_augmentation})")
        train_dataset = LightEstimationDataset(
            train_path, gt_path, img_size=img_size, 
            apply_augmentation=apply_augmentation, is_test=False  # 使用傳入參數
        )
        val_dataset = LightEstimationDataset(
            val_path, gt_path, img_size=img_size,
            apply_augmentation=False, is_test=True
        )
        test_dataset = LightEstimationDataset(
            test_path, gt_path, img_size=img_size,
            apply_augmentation=False, is_test=True
        )
    else:
        # Load all images and split manually
        print("No split directories found, using entire dataset")
        full_dataset = LightEstimationDataset(
            dataset_path, gt_path, img_size=img_size,
            apply_augmentation=True, is_test=False  # Changed to True!
        )
        
        # Split: 70% train, 10% val, 20% test
        total_size = len(full_dataset)
        train_size = int(0.7 * total_size)
        val_size = int(0.1 * total_size)
        test_size = total_size - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # TF uses apply_augmentation=False for training, keep it False
        # train_dataset.dataset.apply_augmentation = False  # Already False from above
        
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    print(f"Train: {len(train_dataset)} samples")
    print(f"Val: {len(val_dataset)} samples")
    print(f"Test: {len(test_dataset)} samples")
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }


if __name__ == "__main__":
    # Test the dataset
    print("Testing LightEstimationDataset...")
    
    dataset_path = "dataset/SynthStreetPublic"
    if os.path.exists(dataset_path):
        dataset = LightEstimationDataset(
            dataset_path, 
            gt_path=os.path.join(dataset_path, "light.csv"),
            img_size=(256, 144)
        )
        
        # Test loading a sample
        sample = dataset[0]
        print(f"Sample keys: {sample.keys()}")
        print(f"Image shape: {sample['image'].shape}")
        print(f"Light direction: {sample['light']}")
        print(f"Filename: {sample['filename']}")
        
        print("\nDataset test passed!")
    else:
        print(f"Dataset path {dataset_path} not found")
