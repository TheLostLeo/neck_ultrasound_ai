#!/usr/bin/env python3
"""Quick test to verify models and training pipeline work correctly.

This script performs a dry-run of the training pipeline without requiring
actual dataset files, useful for testing the implementation.
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))

from models.unet_carotid_segmentation import UNet
from models.fusion_plaque_model import FusionPlaqueModel
from models.cnn_custom_model import CustomCNN
from training.losses import CombinedLoss, DiceLoss, FocalLoss, dice_coefficient, iou_score
from training.training_utils import ModelCheckpoint, EarlyStopping, TrainingLogger


def test_unet():
    """Test U-Net model."""
    print("\n" + "="*60)
    print("Testing U-Net Model")
    print("="*60)
    
    model = UNet(in_channels=1, out_channels=1)
    
    # Test forward pass
    batch_size = 2
    x = torch.randn(batch_size, 1, 256, 256)
    y = model(x)
    
    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Output shape: {y.shape}")
    print(f"✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test with different sizes
    x_large = torch.randn(1, 1, 512, 512)
    y_large = model(x_large)
    print(f"✓ Works with different sizes: {x_large.shape} -> {y_large.shape}")
    
    assert y.shape == x.shape, "Output shape should match input shape"
    print("✓ All U-Net tests passed!")
    
    return model


def test_fusion_model():
    """Test Fusion model."""
    print("\n" + "="*60)
    print("Testing Fusion Model")
    print("="*60)
    
    tabular_dim = 10
    num_classes = 3
    model = FusionPlaqueModel(
        img_channels=1,
        tabular_dim=tabular_dim,
        num_classes=num_classes,
    )
    
    # Test forward pass
    batch_size = 4
    img = torch.randn(batch_size, 1, 256, 256)
    tabular = torch.randn(batch_size, tabular_dim)
    logits = model(img, tabular)
    
    print(f"✓ Image input: {img.shape}")
    print(f"✓ Tabular input: {tabular.shape}")
    print(f"✓ Output logits: {logits.shape}")
    print(f"✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test with softmax
    probs = torch.softmax(logits, dim=1)
    print(f"✓ Probabilities sum to 1: {probs[0].sum():.4f}")
    
    assert logits.shape == (batch_size, num_classes), f"Expected shape ({batch_size}, {num_classes})"
    assert torch.allclose(probs.sum(dim=1), torch.ones(batch_size)), "Probs should sum to 1"
    print("✓ All Fusion model tests passed!")
    
    return model


def test_losses():
    """Test loss functions."""
    print("\n" + "="*60)
    print("Testing Loss Functions")
    print("="*60)
    
    # Segmentation losses
    dice_loss = DiceLoss()
    combined_loss = CombinedLoss()
    
    pred = torch.randn(2, 1, 64, 64)
    target = torch.randint(0, 2, (2, 1, 64, 64)).float()
    
    dice_val = dice_loss(pred, target)
    combined_val = combined_loss(pred, target)
    
    print(f"✓ Dice loss: {dice_val.item():.4f}")
    print(f"✓ Combined loss: {combined_val.item():.4f}")
    
    # Classification loss
    focal_loss = FocalLoss()
    logits = torch.randn(4, 3)
    targets = torch.randint(0, 3, (4,))
    focal_val = focal_loss(logits, targets)
    
    print(f"✓ Focal loss: {focal_val.item():.4f}")
    
    assert dice_val >= 0 and dice_val <= 1, "Dice loss should be in [0, 1]"
    print("✓ All loss tests passed!")


def test_metrics():
    """Test metrics."""
    print("\n" + "="*60)
    print("Testing Metrics")
    print("="*60)
    
    # Perfect prediction
    pred = torch.ones(1, 1, 64, 64) * 10  # High logits
    target = torch.ones(1, 1, 64, 64)
    
    dice = dice_coefficient(pred, target)
    iou = iou_score(pred, target)
    
    print(f"✓ Perfect prediction - Dice: {dice:.4f}, IoU: {iou:.4f}")
    assert dice > 0.99 and iou > 0.99, "Perfect prediction should have Dice/IoU ~1.0"
    
    # Random prediction
    pred_rand = torch.randn(2, 1, 64, 64)
    target_rand = torch.randint(0, 2, (2, 1, 64, 64)).float()
    
    dice_rand = dice_coefficient(pred_rand, target_rand)
    iou_rand = iou_score(pred_rand, target_rand)
    
    print(f"✓ Random prediction - Dice: {dice_rand:.4f}, IoU: {iou_rand:.4f}")
    print("✓ All metrics tests passed!")


def test_training_utils():
    """Test training utilities."""
    print("\n" + "="*60)
    print("Testing Training Utilities")
    print("="*60)
    
    # Test early stopping
    early_stop = EarlyStopping(patience=3, mode='min', verbose=False)
    
    scores = [0.5, 0.4, 0.3, 0.35, 0.36, 0.37]  # Should trigger after 0.3
    stopped = False
    for i, score in enumerate(scores):
        if early_stop(score, i):
            stopped = True
            print(f"✓ Early stopping triggered at epoch {i} (as expected)")
            break
    
    assert stopped, "Early stopping should have triggered"
    
    # Test checkpoint (without saving)
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint = ModelCheckpoint(
            checkpoint_dir=tmpdir,
            model_name='test_model',
            verbose=False,
        )
        
        model = UNet(in_channels=1, out_channels=1)
        optimizer = torch.optim.Adam(model.parameters())
        
        checkpoint.save(
            model=model,
            optimizer=optimizer,
            epoch=1,
            metrics={'val_loss': 0.5, 'dice': 0.8},
        )
        
        # Check file was created
        ckpt_file = Path(tmpdir) / 'test_model_best.pth'
        assert ckpt_file.exists(), "Checkpoint file should be created"
        print(f"✓ Checkpoint saved successfully")
        
        # Test loading
        loaded = checkpoint.load_best(model, optimizer)
        assert loaded['epoch'] == 1, "Loaded epoch should be 1"
        print(f"✓ Checkpoint loaded successfully")
    
    print("✓ All training utilities tests passed!")


def test_custom_cnn():
    """Test Custom CNN model."""
    print("\n" + "="*60)
    print("Testing Custom CNN Model")
    print("="*60)
    
    model = CustomCNN(num_classes=2)
    
    x = torch.randn(4, 1, 256, 256)
    y = model(x)
    
    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Output shape: {y.shape}")
    print(f"✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    assert y.shape == (4, 2), "Output should be (batch_size, num_classes)"
    print("✓ All Custom CNN tests passed!")


def main():
    """Run all tests."""
    print("\n" + "#"*60)
    print("# Model Implementation Verification")
    print("#"*60)
    
    try:
        # Test models
        unet = test_unet()
        fusion = test_fusion_model()
        custom = test_custom_cnn()
        
        # Test training components
        test_losses()
        test_metrics()
        test_training_utils()
        
        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED!")
        print("="*60)
        print("\nYour implementation is ready for training!")
        print("\nNext steps:")
        print("1. Verify datasets: python scripts/verify_datasets.py")
        print("2. Train U-Net: python training/train_segmentation.py --epochs 5")
        print("3. Train Fusion: python training/train_plaque_fusion.py --epochs 5")
        print("\nSee docs/TRAINING.md for detailed instructions.")
        print("="*60 + "\n")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
