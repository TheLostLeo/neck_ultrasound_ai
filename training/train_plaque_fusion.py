"""Complete training script for fusion plaque classification.

Multimodal training combining:
- Ultrasound images (CNN encoder)
- Clinical/tabular features (MLP encoder)
- Fusion head for risk classification

Includes:
- Data loading with augmentation
- Cross-entropy loss with class weights
- Accuracy, F1, confusion matrix metrics
- Model checkpointing
- Early stopping
- Learning rate scheduling
"""
import argparse
import yaml
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# Local imports
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.fusion_plaque_model import FusionPlaqueModel
from training.utils import get_plaque_loaders
from training.losses import MetricsTracker, FocalLoss
from training.training_utils import ModelCheckpoint, EarlyStopping, TrainingLogger, get_lr_scheduler


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> dict:
    """Train for one epoch."""
    model.train()
    metrics = MetricsTracker()
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
    for images, tabular, targets in pbar:
        images = images.to(device)
        tabular = tabular.to(device)
        targets = targets.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images, tabular)
        loss = criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Update metrics
        metrics.update_classification(loss.item(), outputs, targets)
        
        # Update progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return metrics.get_classification_metrics()


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> dict:
    """Validate model."""
    model.eval()
    metrics = MetricsTracker()
    
    pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
    for images, tabular, targets in pbar:
        images = images.to(device)
        tabular = tabular.to(device)
        targets = targets.to(device)
        
        # Forward pass
        outputs = model(images, tabular)
        loss = criterion(outputs, targets)
        
        # Update metrics
        metrics.update_classification(loss.item(), outputs, targets)
        
        # Update progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return metrics.get_classification_metrics()


def main(args):
    """Main training function."""
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    output_dir = Path(config['paths']['outputs_dir'])
    checkpoint_dir = output_dir / 'checkpoints' / 'plaque_fusion'
    log_dir = output_dir / 'logs'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Data loaders
    print("Loading data...")
    images_dir = Path(config['paths']['data_dir']) / 'carotid_plaque' / 'images'
    metadata_csv = Path(config['paths']['data_dir']) / 'carotid_plaque' / 'metadata.csv'
    
    train_loader, val_loader = get_plaque_loaders(
        images_dir=str(images_dir),
        metadata_csv=str(metadata_csv),
        batch_size=args.batch_size or config['training']['batch_size'],
        num_workers=args.num_workers,
        train_val_split=args.train_val_split,
    )
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Get dataset info
    sample_img, sample_tab, sample_target = train_loader.dataset.dataset[0]
    tabular_dim = sample_tab.shape[0]
    
    # Determine number of classes from dataset
    all_targets = []
    for _, _, target in train_loader.dataset:
        all_targets.append(target)
    num_classes = len(np.unique(all_targets))
    
    print(f"Tabular features: {tabular_dim}, Number of classes: {num_classes}")
    
    # Model
    print("Creating model...")
    model = FusionPlaqueModel(
        img_channels=1,
        tabular_dim=tabular_dim,
        num_classes=num_classes,
        img_feature_dim=128,
        tab_feature_dim=128,
        fusion_hidden=128,
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    if args.use_focal_loss:
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
        print("Using Focal Loss for class imbalance")
    else:
        criterion = nn.CrossEntropyLoss()
        print("Using Cross Entropy Loss")
    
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
        model_name='fusion_plaque',
        monitor='loss',  # metric name in results dict
        mode='min',
        save_best_only=True,
    )
    
    early_stopping = EarlyStopping(
        patience=args.patience,
        mode='min',
        verbose=True,
    )
    
    logger = TrainingLogger(
        log_dir=log_dir,
        experiment_name='plaque_fusion',
    )
    
    logger.set_config({
        'model': 'FusionPlaqueModel',
        'batch_size': args.batch_size or config['training']['batch_size'],
        'learning_rate': args.lr or config['training']['learning_rate'],
        'epochs': args.epochs,
        'num_classes': num_classes,
        'tabular_dim': tabular_dim,
        'device': str(device),
    })
    
    # Training loop
    print("\nStarting training...")
    print("=" * 70)
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 70)
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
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
            print(f"\nValidation Confusion Matrix:\n{val_metrics['confusion_matrix']}")
        
        # Log metrics
        logger.log_epoch(epoch, train_metrics, val_metrics)
        
        # Save checkpoint
        checkpoint.save(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=val_metrics,
            scheduler_state_dict=scheduler.state_dict(),
            num_classes=num_classes,
            tabular_dim=tabular_dim,
        )
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning rate: {current_lr:.2e}")
        
        # Early stopping
        if early_stopping(val_metrics['loss'], epoch):
            print(f"\nEarly stopping at epoch {epoch}")
            break
    
    # Print summary
    logger.print_summary()
    
    print("\n" + "=" * 70)
    print("Training completed!")
    print(f"Best model saved to: {checkpoint_dir / 'fusion_plaque_best.pth'}")
    print(f"Training log saved to: {logger.log_file}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fusion model for plaque classification")
    
    # Training parameters
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file path')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size (default from config)')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate (default from config)')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--train_val_split', type=float, default=0.8, help='Train/val split ratio')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--use_focal_loss', action='store_true', help='Use Focal Loss for class imbalance')
    parser.add_argument('--cpu', action='store_true', help='Force CPU usage')
    
    args = parser.parse_args()
    
    main(args)
