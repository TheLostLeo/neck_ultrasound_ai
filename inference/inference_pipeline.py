"""Complete inference pipeline for neck ultrasound AI models.

This module provides the main inference functions for:
1. Segmentation (U-Net) - Carotid artery segmentation
2. Classification (Fusion Model) - Plaque risk classification with clinical data
3. Classification (Custom CNN) - Image-only plaque classification
"""
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import numpy as np
import torch
import cv2

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.unet_carotid_segmentation import UNet
from models.fusion_plaque_model import FusionPlaqueModel
from models.cnn_custom_model import CustomCNN
from inference.preprocess import (
    load_image,
    preprocess_for_segmentation,
    preprocess_for_classification
)
from inference.postprocess import overlay_mask


class SegmentationInference:
    """Inference class for U-Net segmentation model."""
    
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        image_size: int = 256
    ):
        """
        Initialize segmentation inference.
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to run inference on ('cuda' or 'cpu')
            image_size: Input image size for model
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        
        # Load model
        self.model = UNet(in_channels=1, out_channels=1).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✓ Segmentation model loaded from {checkpoint_path}")
        print(f"  Best epoch: {checkpoint['epoch']}")
        print(f"  Metrics: {checkpoint['metrics']}")
    
    def predict(self, image_path: str) -> Dict[str, Any]:
        """
        Run segmentation on an ultrasound image.
        
        Args:
            image_path: Path to input image
        
        Returns:
            Dictionary containing:
            - 'mask': Binary segmentation mask (numpy array)
            - 'mask_overlay': Original image with mask overlay
            - 'dice': Segmentation quality estimate (if ground truth available)
        """
        # Load and preprocess image
        image = load_image(image_path)
        input_tensor = preprocess_for_segmentation(image, self.image_size)
        input_tensor = input_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            output = self.model(input_tensor)
            output = torch.sigmoid(output)  # Convert to probabilities
        
        # Post-process output
        mask = output.squeeze().cpu().numpy()
        mask_binary = (mask > 0.5).astype(np.uint8)  # Threshold at 0.5
        
        # Resize mask back to original image size
        original_h, original_w = image.shape[:2]
        mask_resized = cv2.resize(mask_binary, (original_w, original_h))
        
        # Create overlay visualization
        mask_overlay = overlay_mask(image, mask_resized)
        
        return {
            'mask': mask_resized,
            'mask_probability': cv2.resize(mask, (original_w, original_h)),
            'mask_overlay': mask_overlay,
            'confidence': float(mask.max()),  # Max probability
            'segmented_area': float(mask_binary.sum()) / mask_binary.size,
        }


class FusionClassificationInference:
    """Inference class for Fusion plaque classification model (image + clinical data)."""
    
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        image_size: int = 256,
        num_classes: int = 3,
        tabular_dim: int = 4
    ):
        """
        Initialize fusion classification inference.
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to run inference on
            image_size: Input image size
            num_classes: Number of output classes
            tabular_dim: Number of clinical features
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        self.num_classes = num_classes
        
        # Load model
        self.model = FusionPlaqueModel(
            num_classes=num_classes,
            tabular_dim=tabular_dim
        ).to(self.device)
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Get normalization statistics if available
        self.tabular_mean = checkpoint.get('tabular_mean', None)
        self.tabular_std = checkpoint.get('tabular_std', None)
        
        print(f"✓ Fusion model loaded from {checkpoint_path}")
        print(f"  Best epoch: {checkpoint['epoch']}")
        print(f"  Metrics: {checkpoint['metrics']}")
    
    def predict(
        self,
        image_path: str,
        clinical_features: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Run classification with image and clinical data.
        
        Args:
            image_path: Path to input image
            clinical_features: Clinical data (age, BP, cholesterol, BMI)
                             If None, uses default values
        
        Returns:
            Dictionary containing:
            - 'predicted_class': Predicted class index
            - 'class_probabilities': Probability for each class
            - 'confidence': Confidence of prediction
            - 'risk_level': Risk level name
        """
        # Load and preprocess image
        image = load_image(image_path)
        
        # Use default clinical features if not provided
        if clinical_features is None:
            clinical_features = np.array([60.0, 120.0, 200.0, 25.0])  # Default values
            print("Warning: No clinical features provided, using defaults")
        
        image_tensor, tabular_tensor = preprocess_for_classification(
            image,
            clinical_features,
            self.image_size,
            self.tabular_mean,
            self.tabular_std
        )
        
        image_tensor = image_tensor.to(self.device)
        tabular_tensor = tabular_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            output = self.model(image_tensor, tabular_tensor)
            probabilities = torch.softmax(output, dim=1)
        
        # Get predictions
        probs = probabilities.squeeze().cpu().numpy()
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        
        # Map class to risk level
        risk_levels = ['Low Risk', 'Medium Risk', 'High Risk']
        risk_level = risk_levels[predicted_class] if predicted_class < len(risk_levels) else 'Unknown'
        
        return {
            'predicted_class': predicted_class,
            'class_probabilities': probs.tolist(),
            'confidence': confidence,
            'risk_level': risk_level,
            'clinical_features': clinical_features.tolist() if hasattr(clinical_features, 'tolist') else clinical_features,
        }


class CustomCNNInference:
    """Inference class for Custom CNN (image-only classification)."""
    
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        image_size: int = 256,
        num_classes: int = 3
    ):
        """
        Initialize custom CNN inference.
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to run inference on
            image_size: Input image size
            num_classes: Number of output classes
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        
        # Load model
        self.model = CustomCNN(num_classes=num_classes).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✓ Custom CNN loaded from {checkpoint_path}")
        print(f"  Best epoch: {checkpoint['epoch']}")
        print(f"  Metrics: {checkpoint['metrics']}")
    
    def predict(self, image_path: str) -> Dict[str, Any]:
        """
        Run image-only classification.
        
        Args:
            image_path: Path to input image
        
        Returns:
            Dictionary containing prediction results
        """
        # Load and preprocess image
        image = load_image(image_path)
        image_tensor, _ = preprocess_for_classification(image, None, self.image_size)
        image_tensor = image_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
        
        # Get predictions
        probs = probabilities.squeeze().cpu().numpy()
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        
        # Map class to risk level
        risk_levels = ['Low Risk', 'Medium Risk', 'High Risk']
        risk_level = risk_levels[predicted_class] if predicted_class < len(risk_levels) else 'Unknown'
        
        return {
            'predicted_class': predicted_class,
            'class_probabilities': probs.tolist(),
            'confidence': confidence,
            'risk_level': risk_level,
        }


class UnifiedInferencePipeline:
    """Unified pipeline running all models on an ultrasound image."""
    
    def __init__(
        self,
        segmentation_checkpoint: str,
        fusion_checkpoint: str,
        custom_cnn_checkpoint: str,
        device: Optional[str] = None
    ):
        """
        Initialize unified inference pipeline with all three models.
        
        Args:
            segmentation_checkpoint: Path to U-Net checkpoint
            fusion_checkpoint: Path to Fusion model checkpoint
            custom_cnn_checkpoint: Path to Custom CNN checkpoint
            device: Device to run inference on
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print("Loading models...")
        print("=" * 70)
        
        # Initialize all models
        self.segmentation = SegmentationInference(segmentation_checkpoint, device)
        self.fusion = FusionClassificationInference(fusion_checkpoint, device)
        self.custom_cnn = CustomCNNInference(custom_cnn_checkpoint, device)
        
        print("=" * 70)
        print("✓ All models loaded successfully!\n")
    
    def predict(
        self,
        image_path: str,
        clinical_features: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Run complete inference pipeline.
        
        Args:
            image_path: Path to ultrasound image
            clinical_features: Optional clinical data for fusion model
        
        Returns:
            Comprehensive results from all models
        """
        print(f"\nRunning inference on: {image_path}")
        print("-" * 70)
        
        # Run segmentation
        print("1/3 Running segmentation...")
        seg_results = self.segmentation.predict(image_path)
        print(f"  ✓ Segmented area: {seg_results['segmented_area']:.2%}")
        
        # Run fusion classification
        print("2/3 Running fusion classification...")
        fusion_results = self.fusion.predict(image_path, clinical_features)
        print(f"  ✓ Prediction: {fusion_results['risk_level']} (confidence: {fusion_results['confidence']:.2%})")
        
        # Run custom CNN
        print("3/3 Running custom CNN...")
        cnn_results = self.custom_cnn.predict(image_path)
        print(f"  ✓ Prediction: {cnn_results['risk_level']} (confidence: {cnn_results['confidence']:.2%})")
        
        print("-" * 70)
        
        return {
            'image_path': image_path,
            'segmentation': seg_results,
            'fusion_classification': fusion_results,
            'custom_cnn_classification': cnn_results,
        }


# Convenience functions
def run_segmentation(image_path: str, checkpoint_path: str) -> Dict[str, Any]:
    """Quick segmentation inference."""
    model = SegmentationInference(checkpoint_path)
    return model.predict(image_path)


def run_fusion_classification(
    image_path: str,
    checkpoint_path: str,
    clinical_features: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """Quick fusion classification."""
    model = FusionClassificationInference(checkpoint_path)
    return model.predict(image_path, clinical_features)


def run_custom_cnn(image_path: str, checkpoint_path: str) -> Dict[str, Any]:
    """Quick custom CNN classification."""
    model = CustomCNNInference(checkpoint_path)
    return model.predict(image_path)


def run_complete_inference(
    image_path: str,
    seg_checkpoint: str,
    fusion_checkpoint: str,
    cnn_checkpoint: str,
    clinical_features: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """Run complete pipeline with all three models."""
    pipeline = UnifiedInferencePipeline(seg_checkpoint, fusion_checkpoint, cnn_checkpoint)
    return pipeline.predict(image_path, clinical_features)


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Run inference on ultrasound images")
    parser.add_argument("image", type=str, help="Path to ultrasound image")
    parser.add_argument("--seg-checkpoint", type=str,
                       default="outputs/checkpoints/segmentation/unet_segmentation_best.pth",
                       help="Path to segmentation checkpoint")
    parser.add_argument("--fusion-checkpoint", type=str,
                       default="outputs/checkpoints/plaque_fusion/fusion_plaque_best.pth",
                       help="Path to fusion checkpoint")
    parser.add_argument("--cnn-checkpoint", type=str,
                       default="outputs/checkpoints/custom_cnn/custom_cnn_best.pth",
                       help="Path to custom CNN checkpoint")
    parser.add_argument("--clinical", nargs=4, type=float, metavar=('AGE', 'BP', 'CHOL', 'BMI'),
                       help="Clinical features: age blood_pressure cholesterol bmi")
    
    args = parser.parse_args()
    
    # Prepare clinical features
    clinical = None
    if args.clinical:
        clinical = np.array(args.clinical)
        print(f"Using clinical features: Age={clinical[0]}, BP={clinical[1]}, "
              f"Cholesterol={clinical[2]}, BMI={clinical[3]}")
    
    # Run inference
    results = run_complete_inference(
        args.image,
        args.seg_checkpoint,
        args.fusion_checkpoint,
        args.cnn_checkpoint,
        clinical
    )
    
    # Print summary
    print("\n" + "=" * 70)
    print("INFERENCE SUMMARY")
    print("=" * 70)
    print(f"\nSegmentation:")
    print(f"  Segmented area: {results['segmentation']['segmented_area']:.2%}")
    print(f"  Confidence: {results['segmentation']['confidence']:.2%}")
    
    print(f"\nFusion Classification (Image + Clinical):")
    print(f"  Risk Level: {results['fusion_classification']['risk_level']}")
    print(f"  Confidence: {results['fusion_classification']['confidence']:.2%}")
    print(f"  Class probabilities: {results['fusion_classification']['class_probabilities']}")
    
    print(f"\nCustom CNN (Image Only):")
    print(f"  Risk Level: {results['custom_cnn_classification']['risk_level']}")
    print(f"  Confidence: {results['custom_cnn_classification']['confidence']:.2%}")
    print(f"  Class probabilities: {results['custom_cnn_classification']['class_probabilities']}")
    
    print("\n" + "=" * 70)
