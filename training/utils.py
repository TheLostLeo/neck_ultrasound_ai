"""Data loaders, metrics, and augmentation helpers for training."""
from pathlib import Path
from typing import Tuple, Optional, Callable, List, Dict, Any
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import cv2


class SegmentationDataset(Dataset):
    """Dataset for carotid artery segmentation with images and masks."""
    
    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_size: Tuple[int, int] = (256, 256),
        transform: Optional[Callable] = None,
        mask_transform: Optional[Callable] = None,
    ):
        """
        Args:
            images_dir: Directory containing ultrasound images
            masks_dir: Directory containing binary masks
            image_size: Target size for resizing (height, width)
            transform: Augmentation transform for images
            mask_transform: Augmentation transform for masks
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size
        self.transform = transform
        self.mask_transform = mask_transform
        
        # Find all image files
        self.image_files = sorted([
            f for f in self.images_dir.glob("*") 
            if f.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
        ])
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {images_dir}")
        
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        
        # Load corresponding mask
        mask_path = self.masks_dir / img_path.name
        if not mask_path.exists():
            # Try with different extension
            mask_path = self.masks_dir / (img_path.stem + '.png')
        
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        else:
            # Create empty mask if not found (for testing)
            mask = np.zeros_like(image)
        
        # Resize
        image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)
        
        # Normalize image to [0, 1]
        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)  # Binary threshold
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)
        
        # Add channel dimension and convert to tensors
        image = torch.from_numpy(image).unsqueeze(0)  # [1, H, W]
        mask = torch.from_numpy(mask).unsqueeze(0)    # [1, H, W]
        
        return image, mask


class PlaqueDataset(Dataset):
    """Dataset for plaque risk prediction with images and tabular features."""
    
    def __init__(
        self,
        images_dir: str,
        metadata_csv: str,
        image_size: Tuple[int, int] = (256, 256),
        transform: Optional[Callable] = None,
        tabular_cols: Optional[List[str]] = None,
        target_col: str = 'risk_class',
    ):
        """
        Args:
            images_dir: Directory containing ultrasound images
            metadata_csv: CSV file with tabular features and labels
            image_size: Target size for resizing
            transform: Augmentation transform for images
            tabular_cols: List of column names to use as features (auto-detect if None)
            target_col: Name of target column
        """
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.transform = transform
        
        # Load metadata
        self.metadata = pd.read_csv(metadata_csv)
        
        if target_col not in self.metadata.columns:
            raise ValueError(f"Target column '{target_col}' not found in metadata")
        
        # Auto-detect tabular columns if not specified
        if tabular_cols is None:
            # Use all numeric columns except target and image filename
            self.tabular_cols = [
                col for col in self.metadata.columns 
                if col != target_col and col not in ['filename', 'image_path', 'id']
                and pd.api.types.is_numeric_dtype(self.metadata[col])
            ]
        else:
            self.tabular_cols = tabular_cols
        
        self.target_col = target_col
        
        # Filter rows with valid image files
        valid_rows = []
        for idx, row in self.metadata.iterrows():
            img_name = row.get('filename', row.get('image_path', None))
            if img_name:
                img_path = self.images_dir / img_name
                if img_path.exists():
                    valid_rows.append(idx)
        
        self.metadata = self.metadata.loc[valid_rows].reset_index(drop=True)
        
        if len(self.metadata) == 0:
            raise ValueError(f"No valid image-metadata pairs found")
        
        # Normalize tabular features
        self.tabular_mean = self.metadata[self.tabular_cols].mean()
        self.tabular_std = self.metadata[self.tabular_cols].std().replace(0, 1)
        
    def __len__(self) -> int:
        return len(self.metadata)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        row = self.metadata.iloc[idx]
        
        # Load image
        img_name = row.get('filename', row.get('image_path'))
        img_path = self.images_dir / img_name
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        
        # Resize and normalize
        image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_LINEAR)
        image = image.astype(np.float32) / 255.0
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        
        # Get tabular features
        tabular = row[self.tabular_cols].values.astype(np.float32)
        tabular = (tabular - self.tabular_mean.values.astype(np.float32)) / self.tabular_std.values.astype(np.float32)
        
        # Get target
        target = int(row[self.target_col])
        
        # Convert to tensors
        image = torch.from_numpy(image).unsqueeze(0)  # [1, H, W]
        tabular = torch.from_numpy(tabular).float()    # [num_features] - ensure float32
        
        return image, tabular, target


class AugmentationPipeline:
    """Augmentation transforms for medical images."""
    
    @staticmethod
    def get_train_transforms():
        """Training augmentations."""
        return Compose([
            RandomHorizontalFlip(p=0.5),
            RandomRotation(degrees=10),
            RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            GaussianNoise(var_limit=(10.0, 50.0), p=0.3),
        ])
    
    @staticmethod
    def get_val_transforms():
        """Validation augmentations (minimal/none)."""
        return None


class Compose:
    """Compose multiple transforms."""
    def __init__(self, transforms: List[Callable]):
        self.transforms = transforms
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        for t in self.transforms:
            image = t(image)
        return image


class RandomHorizontalFlip:
    """Randomly flip image horizontally."""
    def __init__(self, p: float = 0.5):
        self.p = p
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        if np.random.rand() < self.p:
            return np.fliplr(image).copy()
        return image


class RandomRotation:
    """Randomly rotate image."""
    def __init__(self, degrees: float = 10):
        self.degrees = degrees
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        angle = np.random.uniform(-self.degrees, self.degrees)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)


class RandomBrightnessContrast:
    """Randomly adjust brightness and contrast."""
    def __init__(self, brightness_limit: float = 0.2, contrast_limit: float = 0.2, p: float = 0.5):
        self.brightness_limit = brightness_limit
        self.contrast_limit = contrast_limit
        self.p = p
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        if np.random.rand() < self.p:
            alpha = 1.0 + np.random.uniform(-self.contrast_limit, self.contrast_limit)
            beta = np.random.uniform(-self.brightness_limit, self.brightness_limit)
            image = np.clip(alpha * image + beta, 0, 1)
        return image


class GaussianNoise:
    """Add Gaussian noise."""
    def __init__(self, var_limit: Tuple[float, float] = (10.0, 50.0), p: float = 0.3):
        self.var_limit = var_limit
        self.p = p
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        if np.random.rand() < self.p:
            var = np.random.uniform(*self.var_limit) / 255.0
            noise = np.random.normal(0, var**0.5, image.shape)
            image = np.clip(image + noise, 0, 1)
        return image.astype(np.float32)


def get_segmentation_loaders(
    images_dir: str,
    masks_dir: str,
    batch_size: int = 8,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (256, 256),
    train_val_split: float = 0.8,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders for segmentation."""
    
    # Create full dataset
    full_dataset = SegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        image_size=image_size,
    )
    
    # Split into train/val
    train_size = int(train_val_split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Apply augmentation to training set
    train_dataset.dataset.transform = AugmentationPipeline.get_train_transforms()
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader


def get_plaque_loaders(
    images_dir: str,
    metadata_csv: str,
    batch_size: int = 8,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (256, 256),
    train_val_split: float = 0.8,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders for plaque classification."""
    
    # Create full dataset
    full_dataset = PlaqueDataset(
        images_dir=images_dir,
        metadata_csv=metadata_csv,
        image_size=image_size,
    )
    
    # Split
    train_size = int(train_val_split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Apply augmentation
    train_dataset.dataset.transform = AugmentationPipeline.get_train_transforms()
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader
