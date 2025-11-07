"""
Training script for Custom CNN plaque classification (image-only baseline).
"""
import os
import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from models.cnn_custom_model import CustomCNN
from training.losses import MetricsTracker, FocalLoss
from training.training_utils import ModelCheckpoint, EarlyStopping, TrainingLogger, get_lr_scheduler


class ImageOnlyPlaqueDataset(Dataset):
    """Dataset for plaque classification using only images (no tabular data)."""
    
    def __init__(
        self,
        images_dir: str,
        metadata_csv: str,
        image_size: Tuple[int, int] = (256, 256),
        transform=None,
        target_col: str = 'risk_class'
    ):
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.transform = transform
        
        # Load metadata
        self.metadata = pd.read_csv(metadata_csv)
        
        if target_col not in self.metadata.columns:
            raise ValueError(f"Target column '{target_col}' not found in metadata")
        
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
    
    def __len__(self) -> int:
        return len(self.metadata)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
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
        
        # Get target
        target = int(row[self.target_col])
        
        # Convert to tensor
        image = torch.from_numpy(image).unsqueeze(0)  # [1, H, W]
        
        return image, target


def get_loaders(args):
    """Create train and validation data loaders."""
    from training.utils import AugmentationPipeline
    
    # Use same augmentation as fusion model
    train_transform = AugmentationPipeline.get_train_transforms()
    val_transform = AugmentationPipeline.get_val_transforms()
    
    # Create datasets (image-only, no tabular features)
    train_dataset = ImageOnlyPlaqueDataset(
        images_dir=args.images_dir,
        metadata_csv=args.metadata_csv,
        image_size=(args.image_size, args.image_size),
        transform=train_transform,
        target_col=args.target_col
    )
    
    val_dataset = ImageOnlyPlaqueDataset(
        images_dir=args.images_dir,
        metadata_csv=args.metadata_csv,
        image_size=(args.image_size, args.image_size),
        transform=val_transform,
        target_col=args.target_col
    )
    
    # Split into train/val
    total_size = len(train_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer, device, metrics):
    """Train for one epoch."""
    model.train()
    metrics.reset()
    
    pbar = tqdm(loader, desc=f"Epoch {metrics.epoch} [Train]")
    for images, targets in pbar:
        images = images.to(device)
        targets = targets.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update metrics
        metrics.update_classification(loss.item(), outputs, targets)
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return metrics.get_classification_metrics()


def validate(model, loader, criterion, device, metrics):
    """Validate the model."""
    model.eval()
    metrics.reset()
    
    with torch.no_grad():
        pbar = tqdm(loader, desc=f"Epoch {metrics.epoch} [Val]")
        for images, targets in pbar:
            images = images.to(device)
            targets = targets.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            # Update metrics
            metrics.update_classification(loss.item(), outputs, targets)
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return metrics.get_classification_metrics()


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    train_loader, val_loader = get_loaders(args)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model
    print("Creating model...")
    model = CustomCNN(num_classes=args.num_classes, dropout=args.dropout).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # Loss function
    if args.use_focal_loss:
        criterion = FocalLoss(alpha=1.0, gamma=2.0)
        print("Using Focal Loss for class imbalance")
    else:
        criterion = nn.CrossEntropyLoss()
        print("Using Cross Entropy Loss")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = get_lr_scheduler(
        optimizer,
        scheduler_type=args.scheduler,
        num_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs
    )
    
    # Training utilities
    checkpoint = ModelCheckpoint(
        checkpoint_dir=str(checkpoint_dir),
        model_name='custom_cnn',
        monitor='f1',  # metric name in results dict
        mode='max'
    )
    
    early_stopping = EarlyStopping(
        patience=args.patience,
        mode='max'  # maximize F1 score
    )
    
    logger = TrainingLogger(
        log_dir=str(log_dir),
        experiment_name='custom_cnn'
    )
    
    # Metrics tracker
    train_metrics = MetricsTracker()
    val_metrics = MetricsTracker()
    train_metrics.epoch = 1
    val_metrics.epoch = 1
    
    # Training loop
    print("\nStarting training...")
    print("=" * 70)
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 70)
        
        train_metrics.epoch = epoch
        val_metrics.epoch = epoch
        
        # Train
        train_results = train_one_epoch(
            model, train_loader, criterion, optimizer, device, train_metrics
        )
        
        # Validate
        val_results = validate(
            model, val_loader, criterion, device, val_metrics
        )
        
        # Print results
        print(f"\nTrain - Loss: {train_results['loss']:.4f} | "
              f"Acc: {train_results['accuracy']:.4f} | "
              f"F1: {train_results['f1']:.4f}")
        
        print(f"Val   - Loss: {val_results['loss']:.4f} | "
              f"Acc: {val_results['accuracy']:.4f} | "
              f"F1: {val_results['f1']:.4f}")
        
        # Print confusion matrix
        if 'confusion_matrix' in val_results:
            print(f"\nValidation Confusion Matrix:")
            print(val_results['confusion_matrix'])
        
        # Log metrics
        logger.log_epoch(epoch, train_results, val_results)
        
        # Save checkpoint
        checkpoint.save(model, optimizer, epoch, val_results)
        
        # Learning rate scheduling
        if scheduler is not None:
            scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning rate: {current_lr:.2e}")
        
        # Early stopping (monitor F1 score)
        if early_stopping(val_results['f1'], epoch):
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
    
    # Close logger
    logger.close()
    
    print("\n" + "=" * 70)
    print("Training completed!")
    print(f"Best model saved to: {checkpoint.best_model_path}")
    print(f"Logs saved to: {log_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Custom CNN for plaque classification')
    
    # Data parameters
    parser.add_argument('--images_dir', type=str, 
                        default='data/carotid_plaque/images',
                        help='Directory containing plaque images')
    parser.add_argument('--metadata_csv', type=str,
                        default='data/carotid_plaque/metadata.csv',
                        help='CSV file with labels')
    parser.add_argument('--target_col', type=str, default='risk_class',
                        help='Target column name in metadata')
    parser.add_argument('--image_size', type=int, default=256,
                        help='Image size for resizing')
    
    # Model parameters
    parser.add_argument('--num_classes', type=int, default=3,
                        help='Number of risk classes')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0001,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    
    # Loss function
    parser.add_argument('--use_focal_loss', action='store_true',
                        help='Use Focal Loss instead of Cross Entropy')
    
    # Scheduler
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'step', 'plateau', 'none'],
                        help='Learning rate scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=0,
                        help='Number of warmup epochs')
    
    # Checkpointing and logging
    parser.add_argument('--checkpoint_dir', type=str,
                        default='outputs/checkpoints/custom_cnn',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str,
                        default='outputs/logs/custom_cnn',
                        help='Directory to save logs')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')
    
    args = parser.parse_args()
    main(args)
