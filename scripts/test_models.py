"""Quick smoke test to verify models can be instantiated and run forward pass.

This script tests:
1. UNet model instantiation and forward pass
2. FusionPlaqueModel instantiation and forward pass
3. Loss functions work correctly
4. Basic dataset loading (if data exists)

Run with: python scripts/test_models.py
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

def test_unet():
    """Test U-Net model."""
    print("=" * 70)
    print("Testing U-Net Model")
    print("-" * 70)
    
    from models.unet_carotid_segmentation import UNet
    from training.losses import CombinedLoss
    
    # Create model
    model = UNet(in_channels=1, out_channels=1)
    print(f"✓ Model created")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    x = torch.randn(2, 1, 256, 256)
    y = model(x)
    print(f"✓ Forward pass successful")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {y.shape}")
    
    # Test loss
    target = torch.randint(0, 2, (2, 1, 256, 256)).float()
    criterion = CombinedLoss(bce_weight=0.5)
    loss = criterion(y, target)
    print(f"✓ Loss computation successful")
    print(f"  Loss value: {loss.item():.4f}")
    
    # Compute simple dice coefficient manually
    with torch.no_grad():
        pred = torch.sigmoid(y)
        pred_binary = (pred > 0.5).float()
        intersection = (pred_binary * target).sum()
        union = pred_binary.sum() + target.sum()
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        print(f"✓ Dice coefficient: {dice.item():.4f}")
    
    print("✓ U-Net test PASSED\n")
    return True


def test_fusion_model():
    """Test Fusion Plaque Model."""
    print("=" * 70)
    print("Testing Fusion Plaque Model")
    print("-" * 70)
    
    from models.fusion_plaque_model import FusionPlaqueModel
    
    # Create model
    model = FusionPlaqueModel(
        img_channels=1,
        tabular_dim=10,
        num_classes=3,
    )
    print(f"✓ Model created")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    img = torch.randn(2, 1, 256, 256)
    tabular = torch.randn(2, 10)
    logits = model(img, tabular)
    print(f"✓ Forward pass successful")
    print(f"  Image input: {img.shape}")
    print(f"  Tabular input: {tabular.shape}")
    print(f"  Output logits: {logits.shape}")
    
    # Test loss
    targets = torch.randint(0, 3, (2,))
    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(logits, targets)
    print(f"✓ Loss computation successful")
    print(f"  Loss value: {loss.item():.4f}")
    
    # Test predictions
    probs = torch.softmax(logits, dim=1)
    preds = probs.argmax(dim=1)
    print(f"✓ Prediction successful")
    print(f"  Predictions: {preds.tolist()}")
    print(f"  Sample probabilities: {probs[0].tolist()}")
    
    print("✓ Fusion model test PASSED\n")
    return True


def test_losses():
    """Test custom loss functions."""
    print("=" * 70)
    print("Testing Loss Functions")
    print("-" * 70)
    
    from training.losses import CombinedLoss, FocalLoss, MetricsTracker
    
    # Test CombinedLoss
    criterion = CombinedLoss(bce_weight=0.5)
    logits = torch.randn(2, 1, 64, 64)
    targets = torch.randint(0, 2, (2, 1, 64, 64)).float()
    loss = criterion(logits, targets)
    print(f"✓ CombinedLoss: {loss.item():.4f}")
    
    # Test FocalLoss
    focal = FocalLoss(alpha=0.25, gamma=2.0)
    logits_cls = torch.randn(4, 3)
    targets_cls = torch.randint(0, 3, (4,))
    loss_focal = focal(logits_cls, targets_cls)
    print(f"✓ FocalLoss: {loss_focal.item():.4f}")
    
    # Test MetricsTracker
    tracker = MetricsTracker()
    tracker.update_segmentation(loss.item(), logits, targets)
    metrics = tracker.get_segmentation_metrics()
    print(f"✓ Segmentation metrics: Dice={metrics['dice']:.4f}, IoU={metrics['iou']:.4f}")
    
    tracker_cls = MetricsTracker()
    tracker_cls.update_classification(loss_focal.item(), logits_cls, targets_cls)
    metrics_cls = tracker_cls.get_classification_metrics()
    print(f"✓ Classification metrics: Acc={metrics_cls['accuracy']:.4f}, F1={metrics_cls['f1']:.4f}")
    
    print("✓ Loss functions test PASSED\n")
    return True


def test_dataset_loading():
    """Test dataset loading (if data exists)."""
    print("=" * 70)
    print("Testing Dataset Loading")
    print("-" * 70)
    
    data_dir = Path("data")
    
    # Check if segmentation data exists
    seg_images = data_dir / "carotid_segmentation" / "images"
    seg_masks = data_dir / "carotid_segmentation" / "masks"
    
    if seg_images.exists() and seg_masks.exists():
        from training.utils import SegmentationDataset
        try:
            dataset = SegmentationDataset(
                str(seg_images),
                str(seg_masks),
                image_size=(256, 256)
            )
            if len(dataset) > 0:
                img, mask = dataset[0]
                print(f"✓ Segmentation dataset loaded: {len(dataset)} samples")
                print(f"  Sample shape: img={img.shape}, mask={mask.shape}")
            else:
                print("⚠ Segmentation dataset empty")
        except Exception as e:
            print(f"⚠ Could not load segmentation dataset: {e}")
    else:
        print("⚠ Segmentation data not found (skipping)")
    
    # Check if plaque data exists
    plaque_images = data_dir / "carotid_plaque" / "images"
    plaque_metadata = data_dir / "carotid_plaque" / "metadata.csv"
    
    if plaque_images.exists() and plaque_metadata.exists():
        from training.utils import PlaqueDataset
        try:
            dataset = PlaqueDataset(
                str(plaque_images),
                str(plaque_metadata),
                image_size=(256, 256)
            )
            if len(dataset) > 0:
                img, tab, target = dataset[0]
                print(f"✓ Plaque dataset loaded: {len(dataset)} samples")
                print(f"  Sample shape: img={img.shape}, tabular={tab.shape}, target={target}")
            else:
                print("⚠ Plaque dataset empty")
        except Exception as e:
            print(f"⚠ Could not load plaque dataset: {e}")
    else:
        print("⚠ Plaque data not found (skipping)")
    
    print("✓ Dataset loading test COMPLETED\n")
    return True


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 20 + "MODEL VERIFICATION TESTS" + " " * 24 + "║")
    print("╚" + "═" * 68 + "╝")
    print()
    
    try:
        # Test models
        test_unet()
        test_fusion_model()
        test_losses()
        test_dataset_loading()
        
        # Summary
        print("=" * 70)
        print("✓ ALL TESTS PASSED!")
        print("=" * 70)
        print("\nYour environment is ready for training.")
        print("\nNext steps:")
        print("  1. Verify your datasets with: python scripts/verify_datasets.py")
        print("  2. Start training segmentation: python training/train_segmentation.py")
        print("  3. Start training fusion: python training/train_plaque_fusion.py")
        print("=" * 70)
        return 0
        
    except Exception as e:
        print("\n" + "=" * 70)
        print("✗ TEST FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nPlease check:")
        print("  1. PyTorch is installed: pip install torch")
        print("  2. All dependencies installed: pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    exit(main())
