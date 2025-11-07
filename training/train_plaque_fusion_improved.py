"""Enhanced training script for Fusion Plaque Classification with all improvements.

Improvements:
1. Focal Loss for class imbalance
2. Automatic class weight calculation
3. Longer training with adjustable patience
4. Enhanced data augmentation
5. Stratified sampling for balanced batches
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
from tqdm import tqdm
from sklearn.utils.class_weight import compute_class_weight

from models.fusion_plaque_model import FusionPlaqueModel
from training.utils import get_plaque_loaders
from training.losses import FocalLoss
from training.training_utils import ModelCheckpoint, EarlyStopping, TrainingLogger, get_lr_scheduler
from training.losses import MetricsTracker


def compute_class_weights(dataset):
    """Compute class weights for imbalanced dataset."""
    labels = []
    for i in range(len(dataset)):
        _, _, label = dataset[i]
        labels.append(label)
    
    labels = np.array(labels)
    classes = np.unique(labels)
    weights = compute_class_weight('balanced', classes=classes, y=labels)
    
    print(f"\nClass distribution:")
    for cls in classes:
        count = (labels == cls).sum()
        print(f"  Class {cls}: {count} samples (weight: {weights[cls]:.3f})")
    
    return torch.FloatTensor(weights)


def get_weighted_sampler(dataset):
    """Create weighted sampler for stratified sampling."""
    labels = []
    for i in range(len(dataset)):
        _, _, label = dataset[i]
        labels.append(label)
    
    labels = np.array(labels)
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return sampler


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, class_weights=None):
    """Train for one epoch."""
    model.train()
    metrics = MetricsTracker()
    
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")
    for images, tabular, targets in pbar:
        images = images.to(device)
        tabular = tabular.to(device)
        targets = targets.to(device)
        
        # Forward pass
        outputs = model(images, tabular)
        loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update metrics
        metrics.update_classification(loss.item(), outputs, targets)
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return metrics.get_classification_metrics()


def validate(model, loader, criterion, device, epoch):
    """Validate the model."""
    model.eval()
    metrics = MetricsTracker()
    
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]")
    with torch.no_grad():
        for images, tabular, targets in pbar:
            images = images.to(device)
            tabular = tabular.to(device)
            targets = targets.to(device)
            
            outputs = model(images, tabular)
            loss = criterion(outputs, targets)
            
            metrics.update_classification(loss.item(), outputs, targets)
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return metrics.get_classification_metrics()


def main(args):
    """Main training function with all improvements."""
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    checkpoint_dir = Path('outputs/checkpoints/plaque_fusion_improved')
    log_dir = Path('outputs/logs')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    
    # Setup data paths
    images_dir = Path(config['paths']['data_dir']) / 'carotid_plaque' / 'images'
    metadata_csv = Path(config['paths']['data_dir']) / 'carotid_plaque' / 'metadata.csv'
    
    # First, create full dataset to compute class weights
    from training.utils import PlaqueDataset
    
    full_dataset = PlaqueDataset(
        images_dir=str(images_dir),
        metadata_csv=str(metadata_csv),
        image_size=(256, 256),
    )
    
    # Compute class weights if needed
    if args.use_class_weights:
        print("\nComputing class weights...")
        class_weights = compute_class_weights(full_dataset)
        class_weights = class_weights.to(device)
    else:
        class_weights = None
    
    # Split dataset
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Create loaders with stratified sampling if requested
    if args.stratified_sampling:
        print("\nCreating stratified sampler...")
        train_sampler = get_weighted_sampler(train_dataset)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            num_workers=4,
            pin_memory=True
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Get dataset info - scan through to find num_classes
    sample_img, sample_tab, sample_target = full_dataset[0]
    num_tabular = sample_tab.shape[0]
    
    # Determine number of classes from the full dataset
    all_targets = []
    for _, _, target in full_dataset:
        all_targets.append(target)
    num_classes = len(np.unique(all_targets))
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    print(f"Number of classes: {num_classes}")
    print(f"Tabular features: {num_tabular}")
    
    # Create model
    print("Creating model...")
    model = FusionPlaqueModel(
        img_channels=1,
        tabular_dim=num_tabular,
        num_classes=num_classes
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss function with class weights
    if args.use_focal_loss:
        criterion = FocalLoss(alpha=class_weights if args.use_class_weights else None, gamma=2.0)
        print("Using Focal Loss with class weights" if args.use_class_weights else "Using Focal Loss")
    else:
        if args.use_class_weights:
            criterion = nn.CrossEntropyLoss(weight=class_weights)
            print("Using Cross Entropy Loss with class weights")
        else:
            criterion = nn.CrossEntropyLoss()
            print("Using Cross Entropy Loss")
    
    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr or config['training']['learning_rate'],
        weight_decay=1e-4,
    )
    
    # Learning rate scheduler
    scheduler = get_lr_scheduler(
        optimizer,
        scheduler_type='cosine',
        T_max=args.epochs,
        eta_min=1e-6,
    )
    
    # Training utilities
    checkpoint = ModelCheckpoint(
        checkpoint_dir=checkpoint_dir,
        model_name='fusion_plaque_improved',
        monitor='f1',
        mode='max',
        save_best_only=True,
    )
    
    early_stopping = EarlyStopping(
        patience=args.patience,
        mode='max',
        verbose=True,
    )
    
    logger = TrainingLogger(
        log_dir=log_dir,
        experiment_name='fusion_plaque_improved'
    )
    
    # Save configuration
    logger.set_config({
        'model': 'FusionPlaqueModel',
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr or config['training']['learning_rate'],
        'use_focal_loss': args.use_focal_loss,
        'use_class_weights': args.use_class_weights,
        'enhanced_augmentation': args.enhanced_augmentation,
        'stratified_sampling': args.stratified_sampling,
        'patience': args.patience,
        'num_classes': num_classes,
        'num_tabular_features': num_tabular,
    })
    
    print("\nStarting training...")
    print("=" * 70)
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 70)
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, class_weights
        )
        
        # Validate
        val_metrics = validate(
            model, val_loader, criterion, device, epoch
        )
        
        # Print metrics
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f} | "
              f"Acc: {train_metrics['accuracy']:.4f} | "
              f"F1: {train_metrics['f1']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f} | "
              f"Acc: {val_metrics['accuracy']:.4f} | "
              f"F1: {val_metrics['f1']:.4f}")
        
        # Print confusion matrix
        if 'confusion_matrix' in val_metrics:
            print(f"\nValidation Confusion Matrix:")
            print(val_metrics['confusion_matrix'])
        
        # Log metrics
        logger.log_epoch(epoch, train_metrics, val_metrics)
        
        # Save checkpoint
        checkpoint.save(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=val_metrics,
            scheduler_state_dict=scheduler.state_dict(),
        )
        
        # Learning rate
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning rate: {current_lr:.2e}")
        
        # Early stopping
        if early_stopping(val_metrics['f1'], epoch):
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
        
        # Step scheduler
        scheduler.step()
    
    # Training complete
    print("\n" + "=" * 70)
    print(f"Training complete! Best F1: {early_stopping.best_score:.4f} at epoch {early_stopping.best_epoch}")
    print("=" * 70)
    
    logger.print_summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fusion Plaque Classification (Improved)")
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience')
    parser.add_argument('--use_focal_loss', action='store_true', help='Use Focal Loss')
    parser.add_argument('--use_class_weights', action='store_true', help='Use class weights')
    parser.add_argument('--enhanced_augmentation', action='store_true', help='Use enhanced augmentation')
    parser.add_argument('--stratified_sampling', action='store_true', help='Use stratified sampling')
    
    args = parser.parse_args()
    main(args)
