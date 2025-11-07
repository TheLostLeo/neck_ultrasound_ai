"""
Enhanced Custom CNN Training Script with All Improvements:
1. Focal Loss for class imbalance
2. Class weights
3. Longer training (100 epochs, patience=20)
4. Enhanced data augmentation
5. Stratified sampling for balanced batches
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from models.cnn_custom_model import CustomCNN
from training.training_utils import ModelCheckpoint, EarlyStopping, TrainingLogger
from training.losses import MetricsTracker


class ImageOnlyPlaqueDataset(torch.utils.data.Dataset):
    """Dataset for plaque classification using only images (no tabular data)."""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image as grayscale (CustomCNN expects 1 channel)
        image = Image.open(self.image_paths[idx]).convert('L')
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        return image, label


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # Class weights
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def compute_class_weights(labels):
    """Compute balanced class weights using sklearn"""
    unique_classes = np.unique(labels)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=labels
    )
    return torch.FloatTensor(class_weights)


def get_weighted_sampler(labels):
    """Create WeightedRandomSampler for stratified sampling"""
    # Count samples per class
    class_counts = np.bincount(labels)
    
    # Weight = 1 / count for each class
    class_weights = 1.0 / class_counts
    
    # Assign weight to each sample based on its class
    sample_weights = class_weights[labels]
    
    # Create sampler
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return sampler


def get_transforms(enhanced=False):
    """Get data augmentation transforms for grayscale images"""
    if enhanced:
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            # Grayscale normalization (single channel)
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    return train_transform, val_transform


def train_one_epoch(model, dataloader, criterion, optimizer, device, metrics_tracker):
    """Train for one epoch"""
    model.train()
    metrics_tracker.reset()
    
    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        # Track metrics
        metrics_tracker.update_classification(loss.item(), outputs, labels)
    
    return metrics_tracker.get_classification_metrics()


def validate(model, dataloader, criterion, device, metrics_tracker):
    """Validate model"""
    model.eval()
    metrics_tracker.reset()
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            metrics_tracker.update_classification(loss.item(), outputs, labels)
    
    return metrics_tracker.get_classification_metrics()


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*70}")
    print(f"ENHANCED CUSTOM CNN TRAINING")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"\nImprovements enabled:")
    print(f"  • Focal Loss: {args.use_focal_loss}")
    print(f"  • Class Weights: {args.use_class_weights}")
    print(f"  • Enhanced Augmentation: {args.enhanced_augmentation}")
    print(f"  • Stratified Sampling: {args.stratified_sampling}")
    print(f"  • Training: {args.epochs} epochs, patience={args.patience}")
    print(f"{'='*70}\n")
    
    # Load data
    data_dir = project_root / 'data' / 'carotid_plaque'
    metadata = pd.read_csv(data_dir / 'metadata.csv')
    
    # Prepare data
    image_paths = metadata['filename'].apply(lambda x: str(data_dir / 'images' / x)).tolist()
    labels = metadata['risk_class'].values
    
    # Split data
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"Dataset split:")
    print(f"  Training samples: {len(train_paths)}")
    print(f"  Validation samples: {len(val_paths)}")
    print(f"\nClass distribution (training):")
    unique, counts = np.unique(train_labels, return_counts=True)
    for cls, count in zip(unique, counts):
        risk_names = ['Low Risk', 'Medium Risk', 'High Risk']
        print(f"  {risk_names[cls]}: {count} samples ({count/len(train_labels)*100:.1f}%)")
    
    # Compute class weights if requested
    class_weights = None
    if args.use_class_weights:
        class_weights = compute_class_weights(train_labels)
        print(f"\nComputed class weights:")
        for i, weight in enumerate(class_weights):
            risk_names = ['Low Risk', 'Medium Risk', 'High Risk']
            print(f"  {risk_names[i]}: {weight:.4f}")
        class_weights = class_weights.to(device)
    
    # Get transforms
    train_transform, val_transform = get_transforms(args.enhanced_augmentation)
    
    # Create datasets (no tabular data for Custom CNN)
    train_dataset = ImageOnlyPlaqueDataset(
        train_paths, 
        train_labels,
        transform=train_transform
    )
    
    val_dataset = ImageOnlyPlaqueDataset(
        val_paths,
        val_labels,
        transform=val_transform
    )
    
    # Create dataloaders with optional stratified sampling
    if args.stratified_sampling:
        print(f"\nUsing stratified sampling for balanced batches")
        train_sampler = get_weighted_sampler(train_labels)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            num_workers=4
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4
        )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )
    
    # Create model
    model = CustomCNN(num_classes=3).to(device)
    
    # Setup loss function
    if args.use_focal_loss:
        print(f"\nUsing Focal Loss (gamma={args.focal_gamma})")
        criterion = FocalLoss(alpha=class_weights, gamma=args.focal_gamma)
    else:
        print(f"\nUsing Cross Entropy Loss")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Setup optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Setup training utilities
    metrics_tracker = MetricsTracker()
    
    checkpoint_dir = project_root / 'outputs' / 'checkpoints' / 'custom_cnn_improved'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    model_checkpoint = ModelCheckpoint(
        checkpoint_dir=str(checkpoint_dir),
        model_name='custom_cnn_improved',
        monitor='f1',
        mode='max',
        save_best_only=True
    )
    
    early_stopping = EarlyStopping(patience=args.patience, mode='max')
    
    log_file = project_root / 'outputs' / 'logs' / 'custom_cnn_improved_training.log'
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = TrainingLogger(str(log_file))
    
    # Training loop
    print(f"\n{'='*70}")
    print(f"STARTING TRAINING")
    print(f"{'='*70}\n")
    
    for epoch in range(args.epochs):
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, metrics_tracker
        )
        
        # Validate
        val_metrics = validate(
            model, val_loader, criterion, device, metrics_tracker
        )
        
        # Update learning rate
        scheduler.step(val_metrics['loss'])
        
        # Log metrics
        logger.log_epoch(epoch + 1, train_metrics, val_metrics)
        
        # Print progress
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.2%}, F1: {train_metrics['f1']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.2%}, F1: {val_metrics['f1']:.4f}")
        
        # Save best model
        model_checkpoint.save(
            model=model,
            optimizer=optimizer,
            epoch=epoch + 1,
            metrics=val_metrics,
            scheduler_state_dict=scheduler.state_dict()
        )
        
        # Check early stopping
        if early_stopping(val_metrics['f1'], epoch + 1):
            print(f"\n{'='*70}")
            print(f"Early stopping triggered at epoch {epoch+1}")
            print(f"Best F1 Score: {early_stopping.best_score:.4f}")
            print(f"{'='*70}\n")
            break
    
    # Save final model
    final_checkpoint_path = checkpoint_dir / 'custom_cnn_improved_final.pth'
    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_metrics': val_metrics,
        'best_f1': early_stopping.best_score
    }, final_checkpoint_path)
    
    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"Best model saved to: {checkpoint_dir / (model_checkpoint.model_name + '_best.pth')}")
    print(f"Final model saved to: {final_checkpoint_path}")
    print(f"Training log saved to: {log_file}")
    print(f"\nBest Performance:")
    print(f"  F1 Score: {early_stopping.best_score:.4f}")
    print(f"  Stopped at epoch: {epoch + 1}")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Enhanced Custom CNN Training')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs (default: 100)')
    parser.add_argument('--batch_size', type=int, default=24,
                       help='Batch size (default: 24)')
    parser.add_argument('--lr', type=float, default=0.0001,
                       help='Learning rate (default: 0.0001)')
    parser.add_argument('--patience', type=int, default=20,
                       help='Early stopping patience (default: 20)')
    
    # Improvement flags
    parser.add_argument('--use_focal_loss', action='store_true',
                       help='Use Focal Loss instead of Cross Entropy')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                       help='Gamma parameter for Focal Loss (default: 2.0)')
    parser.add_argument('--use_class_weights', action='store_true',
                       help='Use computed class weights')
    parser.add_argument('--enhanced_augmentation', action='store_true',
                       help='Use enhanced data augmentation')
    parser.add_argument('--stratified_sampling', action='store_true',
                       help='Use stratified sampling for balanced batches')
    
    args = parser.parse_args()
    main(args)
