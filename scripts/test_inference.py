#!/usr/bin/env python3
"""Test script to demonstrate inference pipeline usage.

This script shows how to use the trained models for inference.
"""
import sys
from pathlib import Path
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.inference_pipeline import (
    SegmentationInference,
    FusionClassificationInference,
    CustomCNNInference,
    UnifiedInferencePipeline
)


def test_model_loading():
    """Test loading all three models."""
    print("\n" + "=" * 70)
    print("TESTING MODEL LOADING")
    print("=" * 70 + "\n")
    
    # Define checkpoint paths
    seg_checkpoint = "outputs/checkpoints/segmentation/unet_segmentation_best.pth"
    fusion_checkpoint = "outputs/checkpoints/plaque_fusion/fusion_plaque_best.pth"
    cnn_checkpoint = "outputs/checkpoints/custom_cnn/custom_cnn_best.pth"
    
    try:
        print("1/3 Loading U-Net segmentation model...")
        seg_model = SegmentationInference(seg_checkpoint)
        print("✓ Success!\n")
        
        print("2/3 Loading Fusion classification model...")
        fusion_model = FusionClassificationInference(fusion_checkpoint)
        print("✓ Success!\n")
        
        print("3/3 Loading Custom CNN model...")
        cnn_model = CustomCNNInference(cnn_checkpoint)
        print("✓ Success!\n")
        
        print("=" * 70)
        print("✓ ALL MODELS LOADED SUCCESSFULLY!")
        print("=" * 70)
        
        return True
        
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        print("\nMake sure you have trained all models first:")
        print("  python training/train_segmentation.py")
        print("  python training/train_plaque_fusion.py")
        print("  python training/train_custom_cnn.py")
        return False
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        return False


def test_unified_pipeline():
    """Test unified inference pipeline."""
    print("\n" + "=" * 70)
    print("TESTING UNIFIED PIPELINE")
    print("=" * 70 + "\n")
    
    # Define checkpoint paths
    seg_checkpoint = "outputs/checkpoints/segmentation/unet_segmentation_best.pth"
    fusion_checkpoint = "outputs/checkpoints/plaque_fusion/fusion_plaque_best.pth"
    cnn_checkpoint = "outputs/checkpoints/custom_cnn/custom_cnn_best.pth"
    
    try:
        # Initialize unified pipeline
        pipeline = UnifiedInferencePipeline(
            seg_checkpoint,
            fusion_checkpoint,
            cnn_checkpoint
        )
        
        print("✓ Unified pipeline initialized successfully!")
        print("\nThe pipeline is ready to run inference on images.")
        print("\nUsage example:")
        print("  results = pipeline.predict('path/to/image.png', clinical_features)")
        print("  # clinical_features = np.array([age, blood_pressure, cholesterol, bmi])")
        
        return True
        
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        return False
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        return False


def show_usage_examples():
    """Show usage examples."""
    print("\n" + "=" * 70)
    print("USAGE EXAMPLES")
    print("=" * 70 + "\n")
    
    print("1. Complete Pipeline (All 3 models):")
    print("-" * 70)
    print("""
from inference.inference_pipeline import UnifiedInferencePipeline
import numpy as np

# Initialize pipeline
pipeline = UnifiedInferencePipeline(
    segmentation_checkpoint='outputs/checkpoints/segmentation/unet_segmentation_best.pth',
    fusion_checkpoint='outputs/checkpoints/plaque_fusion/fusion_plaque_best.pth',
    custom_cnn_checkpoint='outputs/checkpoints/custom_cnn/custom_cnn_best.pth'
)

# Run inference with clinical data
clinical = np.array([65, 140, 220, 28.5])  # age, BP, cholesterol, BMI
results = pipeline.predict('image.png', clinical)

# Access results
print(f"Segmented area: {results['segmentation']['segmented_area']:.2%}")
print(f"Fusion prediction: {results['fusion_classification']['risk_level']}")
print(f"CNN prediction: {results['custom_cnn_classification']['risk_level']}")
""")
    
    print("\n2. Individual Model Inference:")
    print("-" * 70)
    print("""
# Segmentation only
from inference.inference_pipeline import SegmentationInference

seg_model = SegmentationInference('outputs/checkpoints/segmentation/unet_segmentation_best.pth')
result = seg_model.predict('image.png')
mask = result['mask']  # Binary segmentation mask
overlay = result['mask_overlay']  # Visualization

# Classification only
from inference.inference_pipeline import FusionClassificationInference
import numpy as np

fusion_model = FusionClassificationInference('outputs/checkpoints/plaque_fusion/fusion_plaque_best.pth')
clinical = np.array([65, 140, 220, 28.5])
result = fusion_model.predict('image.png', clinical)
print(f"Risk level: {result['risk_level']}, Confidence: {result['confidence']:.2%}")
""")
    
    print("\n3. Command Line Inference:")
    print("-" * 70)
    print("""
# Run from terminal with clinical features
python inference/inference_pipeline.py image.png --clinical 65 140 220 28.5

# Run with default clinical features
python inference/inference_pipeline.py image.png

# Specify custom checkpoint paths
python inference/inference_pipeline.py image.png \\
    --seg-checkpoint path/to/seg.pth \\
    --fusion-checkpoint path/to/fusion.pth \\
    --cnn-checkpoint path/to/cnn.pth \\
    --clinical 65 140 220 28.5
""")
    
    print("\n" + "=" * 70)


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 20 + "INFERENCE PIPELINE TESTS" + " " * 24 + "║")
    print("╚" + "═" * 68 + "╝")
    
    # Test model loading
    if not test_model_loading():
        return 1
    
    # Test unified pipeline
    if not test_unified_pipeline():
        return 1
    
    # Show usage examples
    show_usage_examples()
    
    print("\n" + "=" * 70)
    print("✓ ALL TESTS PASSED!")
    print("=" * 70)
    print("\nYour inference pipeline is ready to use!")
    print("\nNext steps:")
    print("  1. Test on a real image:")
    print("     python inference/inference_pipeline.py path/to/ultrasound.png")
    print("  2. Integrate into your webapp")
    print("  3. Deploy to production!")
    print("=" * 70 + "\n")
    
    return 0


if __name__ == "__main__":
    exit(main())
