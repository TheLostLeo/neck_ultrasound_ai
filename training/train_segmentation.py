"""Complete training script for U-Net carotid segmentation.

Includes:
- Data loading with augmentation
- Combined BCE+Dice loss
- Dice and IoU metrics
- Model checkpointing
- Early stopping
- Learning rate scheduling
- Progress logging
"""
import argparse
import yaml
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Local imports
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.unet_carotid_segmentation import UNet
from training.utils import get_segmentation_loaders
from training.losses import CombinedLoss, MetricsTracker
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
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Update metrics
        metrics.update_segmentation(loss.item(), outputs, masks)
        
        # Update progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return metrics.get_segmentation_metrics()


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
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        # Update metrics
        metrics.update_segmentation(loss.item(), outputs, masks)
        
        # Update progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    return metrics.get_segmentation_metrics()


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
    checkpoint_dir = output_dir / 'checkpoints' / 'segmentation'
    log_dir = output_dir / 'logs'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Data loaders
    print("Loading data...")
    images_dir = Path(config['paths']['data_dir']) / 'carotid_segmentation' / 'images'
    masks_dir = Path(config['paths']['data_dir']) / 'carotid_segmentation' / 'masks'
    
    train_loader, val_loader = get_segmentation_loaders(
        images_dir=str(images_dir),
        masks_dir=str(masks_dir),
        batch_size=args.batch_size or config['training']['batch_size'],
        num_workers=args.num_workers,
        train_val_split=args.train_val_split,
    )
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Model
    print("Creating model...")
    model = UNet(
        in_channels=1,
        out_channels=1,
        bilinear=True,
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    # CombinedLoss uses BCE weight; Dice component is implicit in the combined loss
    criterion = CombinedLoss(bce_weight=0.5)
    
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr or config['training']['learning_rate'],
        weight_decay=1e-5,
    )
    
    # Learning rate scheduler
    scheduler = get_lr_scheduler(
        optimizer,
        scheduler_type='cosine',
        T_max=args.epochs,
        eta_min=1e-6,
    )
    
    # Training utilities
    # Checkpoint callback
    checkpoint = ModelCheckpoint(
        checkpoint_dir=str(checkpoint_dir),
        model_name='unet_segmentation',
        monitor='loss',  # metric name in results dict
        mode='min'
    )
    
    early_stopping = EarlyStopping(
        patience=args.patience,
        mode='min',
        verbose=True,
    )
    
    logger = TrainingLogger(
        log_dir=log_dir,
        experiment_name='segmentation',
    )
    
    logger.set_config({
        'model': 'UNet',
        'batch_size': args.batch_size or config['training']['batch_size'],
        'learning_rate': args.lr or config['training']['learning_rate'],
        'epochs': args.epochs,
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
              f"Dice: {train_metrics['dice']:.4f} | "
              f"IoU: {train_metrics['iou']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f} | "
              f"Dice: {val_metrics['dice']:.4f} | "
              f"IoU: {val_metrics['iou']:.4f}")
        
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
    print(f"Best model saved to: {checkpoint_dir / 'unet_segmentation_best.pth'}")
    print(f"Training log saved to: {logger.log_file}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net for carotid segmentation")
    
    # Training parameters
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file path')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size (default from config)')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate (default from config)')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--train_val_split', type=float, default=0.8, help='Train/val split ratio')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--cpu', action='store_true', help='Force CPU usage')
    
    args = parser.parse_args()
    
    main(args)
