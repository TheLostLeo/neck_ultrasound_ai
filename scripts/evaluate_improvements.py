"""
Evaluation script to compare OLD vs IMPROVED models.

Compares:
1. U-Net Segmentation: old vs improved (if retrained)
2. Fusion Classification: old vs improved
3. Custom CNN: old vs improved

Generates:
- Confusion matrices side-by-side
- Performance metrics comparison
- Risk prediction examples
"""

import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from models.unet_carotid_segmentation import UNet
from models.fusion_plaque_model import FusionPlaqueModel
from models.cnn_custom_model import CustomCNN
from torchvision import transforms


def load_models(device):
    """Load both old and improved models"""
    print("Loading models...")
    
    checkpoint_dir = project_root / 'outputs' / 'checkpoints'
    
    models = {}
    
    # Load old models
    print("  Loading OLD models...")
    try:
        # Old U-Net
        unet_old = UNet(in_channels=1, out_channels=1).to(device)
        old_unet_ckpt = torch.load(
            checkpoint_dir / 'segmentation' / 'unet_segmentation_best.pth',
            map_location=device,
            weights_only=False
        )
        unet_old.load_state_dict(old_unet_ckpt['model_state_dict'])
        unet_old.eval()
        models['unet_old'] = unet_old
        print("    ✓ U-Net (old)")
    except Exception as e:
        print(f"    ✗ U-Net (old): {e}")
    
    try:
        # Old Fusion
        fusion_old = FusionPlaqueModel(img_channels=1, tabular_dim=4, num_classes=3).to(device)
        old_fusion_ckpt = torch.load(
            checkpoint_dir / 'plaque_fusion' / 'plaque_fusion_best.pth',
            map_location=device,
            weights_only=False
        )
        fusion_old.load_state_dict(old_fusion_ckpt['model_state_dict'])
        fusion_old.eval()
        models['fusion_old'] = fusion_old
        print("    ✓ Fusion (old)")
    except Exception as e:
        print(f"    ✗ Fusion (old): {e}")
    
    try:
        # Old Custom CNN
        cnn_old = CustomCNN(num_classes=3).to(device)
        old_cnn_ckpt = torch.load(
            checkpoint_dir / 'custom_cnn' / 'custom_cnn_best.pth',
            map_location=device,
            weights_only=False
        )
        cnn_old.load_state_dict(old_cnn_ckpt['model_state_dict'])
        cnn_old.eval()
        models['cnn_old'] = cnn_old
        print("    ✓ Custom CNN (old)")
    except Exception as e:
        print(f"    ✗ Custom CNN (old): {e}")
    
    # Load improved models
    print("  Loading IMPROVED models...")
    try:
        # Improved U-Net (if exists)
        unet_new = UNet(in_channels=1, out_channels=1).to(device)
        new_unet_ckpt = torch.load(
            checkpoint_dir / 'segmentation' / 'unet_segmentation_best.pth',
            map_location=device,
            weights_only=False
        )
        unet_new.load_state_dict(new_unet_ckpt['model_state_dict'])
        unet_new.eval()
        models['unet_new'] = unet_new
        print("    ✓ U-Net (improved)")
    except Exception as e:
        print(f"    ✗ U-Net (improved): {e}")
    
    try:
        # Improved Fusion
        fusion_new = FusionPlaqueModel(img_channels=1, tabular_dim=4, num_classes=3).to(device)
        new_fusion_ckpt = torch.load(
            checkpoint_dir / 'plaque_fusion_improved' / 'fusion_plaque_improved_best.pth',
            map_location=device,
            weights_only=False
        )
        fusion_new.load_state_dict(new_fusion_ckpt['model_state_dict'])
        fusion_new.eval()
        models['fusion_new'] = fusion_new
        print("    ✓ Fusion (improved)")
    except Exception as e:
        print(f"    ✗ Fusion (improved): {e}")
    
    try:
        # Improved Custom CNN
        cnn_new = CustomCNN(num_classes=3).to(device)
        new_cnn_ckpt = torch.load(
            checkpoint_dir / 'custom_cnn_improved' / 'custom_cnn_improved_best.pth',
            map_location=device,
            weights_only=False
        )
        cnn_new.load_state_dict(new_cnn_ckpt['model_state_dict'])
        cnn_new.eval()
        models['cnn_new'] = cnn_new
        print("    ✓ Custom CNN (improved)")
    except Exception as e:
        print(f"    ✗ Custom CNN (improved): {e}")
    
    return models


def load_test_data():
    """Load test images and labels"""
    data_dir = project_root / 'data' / 'carotid_plaque'
    metadata = pd.read_csv(data_dir / 'metadata.csv')
    
    # Sample 50 random test images (stratified)
    test_samples = []
    for cls in [0, 1, 2]:
        cls_samples = metadata[metadata['risk_class'] == cls].sample(n=min(17, len(metadata[metadata['risk_class'] == cls])), random_state=42)
        test_samples.append(cls_samples)
    
    test_data = pd.concat(test_samples)
    
    image_paths = test_data['filename'].apply(lambda x: str(data_dir / 'images' / x)).tolist()
    labels = test_data['risk_class'].values
    tabular_features = test_data[['age', 'blood_pressure', 'cholesterol', 'bmi']].values
    
    return image_paths, labels, tabular_features


def evaluate_classification(model, image_paths, labels, tabular_features, device, model_name):
    """Evaluate classification model"""
    # Determine if model needs grayscale (Custom CNN) or RGB (Fusion)
    if 'fusion' in model_name:
        # Fusion model uses grayscale
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        convert_mode = 'L'
    else:
        # Custom CNN uses grayscale
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        convert_mode = 'L'
    
    predictions = []
    
    with torch.no_grad():
        for img_path, tab_feats in zip(image_paths, tabular_features):
            # Load image
            image = Image.open(img_path).convert(convert_mode)
            image_tensor = transform(image).unsqueeze(0).to(device)
            
            # Normalize tabular features (simple normalization)
            tab_tensor = torch.FloatTensor(tab_feats).unsqueeze(0).to(device)
            tab_tensor = (tab_tensor - tab_tensor.mean()) / (tab_tensor.std() + 1e-6)
            
            # Predict
            if 'fusion' in model_name:
                output = model(image_tensor, tab_tensor)
            else:  # Custom CNN
                output = model(image_tensor)
            
            pred = output.argmax(dim=1).item()
            predictions.append(pred)
    
    predictions = np.array(predictions)
    
    # Compute metrics
    cm = confusion_matrix(labels, predictions)
    report = classification_report(labels, predictions, target_names=['Low Risk', 'Medium Risk', 'High Risk'], output_dict=True)
    
    return predictions, cm, report


def plot_comparison(old_cm, new_cm, old_report, new_report, model_name, save_path):
    """Plot confusion matrix comparison"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot old confusion matrix
    sns.heatmap(old_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Low', 'Med', 'High'],
                yticklabels=['Low', 'Med', 'High'])
    axes[0].set_title(f'{model_name} - OLD\nF1: {old_report["weighted avg"]["f1-score"]:.3f}, Acc: {old_report["accuracy"]:.3f}')
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')
    
    # Plot new confusion matrix
    sns.heatmap(new_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=['Low', 'Med', 'High'],
                yticklabels=['Low', 'Med', 'High'])
    axes[1].set_title(f'{model_name} - IMPROVED\nF1: {new_report["weighted avg"]["f1-score"]:.3f}, Acc: {new_report["accuracy"]:.3f}')
    axes[1].set_ylabel('True Label')
    axes[1].set_xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved comparison plot: {save_path}")
    plt.close()


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*70}")
    print(f"MODEL IMPROVEMENT EVALUATION")
    print(f"{'='*70}")
    print(f"Device: {device}\n")
    
    # Load models
    models = load_models(device)
    
    if not models:
        print("ERROR: No models found!")
        return
    
    # Load test data
    print("\nLoading test data...")
    image_paths, labels, tabular_features = load_test_data()
    print(f"  Test samples: {len(labels)}")
    print(f"  Class distribution: {np.bincount(labels)}")
    
    # Create output directory
    output_dir = project_root / 'outputs' / 'evaluation'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print("EVALUATING CLASSIFICATION MODELS")
    print(f"{'='*70}\n")
    
    # Evaluate Fusion models
    if 'fusion_old' in models and 'fusion_new' in models:
        print("Fusion Model Comparison:")
        print("-" * 70)
        
        # Old model
        old_preds, old_cm, old_report = evaluate_classification(
            models['fusion_old'], image_paths, labels, tabular_features, device, 'fusion_old'
        )
        print(f"  OLD Fusion:")
        print(f"    Accuracy: {old_report['accuracy']:.3f}")
        print(f"    F1 Score: {old_report['weighted avg']['f1-score']:.3f}")
        print(f"    High Risk Recall: {old_report['High Risk']['recall']:.3f}")
        
        # New model
        new_preds, new_cm, new_report = evaluate_classification(
            models['fusion_new'], image_paths, labels, tabular_features, device, 'fusion_new'
        )
        print(f"  IMPROVED Fusion:")
        print(f"    Accuracy: {new_report['accuracy']:.3f}")
        print(f"    F1 Score: {new_report['weighted avg']['f1-score']:.3f}")
        print(f"    High Risk Recall: {new_report['High Risk']['recall']:.3f}")
        
        # Improvement
        f1_improvement = new_report['weighted avg']['f1-score'] - old_report['weighted avg']['f1-score']
        acc_improvement = new_report['accuracy'] - old_report['accuracy']
        high_risk_improvement = new_report['High Risk']['recall'] - old_report['High Risk']['recall']
        
        print(f"\n  IMPROVEMENT:")
        print(f"    F1 Score: {f1_improvement:+.3f} ({f1_improvement/old_report['weighted avg']['f1-score']*100:+.1f}%)")
        print(f"    Accuracy: {acc_improvement:+.3f} ({acc_improvement/old_report['accuracy']*100:+.1f}%)")
        print(f"    High Risk Recall: {high_risk_improvement:+.3f}")
        
        # Plot
        plot_comparison(old_cm, new_cm, old_report, new_report, 'Fusion Model',
                       output_dir / 'fusion_comparison.png')
        print()
    
    # Evaluate Custom CNN models
    if 'cnn_old' in models and 'cnn_new' in models:
        print("Custom CNN Comparison:")
        print("-" * 70)
        
        # Old model
        old_preds, old_cm, old_report = evaluate_classification(
            models['cnn_old'], image_paths, labels, tabular_features, device, 'cnn_old'
        )
        print(f"  OLD Custom CNN:")
        print(f"    Accuracy: {old_report['accuracy']:.3f}")
        print(f"    F1 Score: {old_report['weighted avg']['f1-score']:.3f}")
        print(f"    High Risk Recall: {old_report['High Risk']['recall']:.3f}")
        
        # New model
        new_preds, new_cm, new_report = evaluate_classification(
            models['cnn_new'], image_paths, labels, tabular_features, device, 'cnn_new'
        )
        print(f"  IMPROVED Custom CNN:")
        print(f"    Accuracy: {new_report['accuracy']:.3f}")
        print(f"    F1 Score: {new_report['weighted avg']['f1-score']:.3f}")
        print(f"    High Risk Recall: {new_report['High Risk']['recall']:.3f}")
        
        # Improvement
        f1_improvement = new_report['weighted avg']['f1-score'] - old_report['weighted avg']['f1-score']
        acc_improvement = new_report['accuracy'] - old_report['accuracy']
        high_risk_improvement = new_report['High Risk']['recall'] - old_report['High Risk']['recall']
        
        print(f"\n  IMPROVEMENT:")
        print(f"    F1 Score: {f1_improvement:+.3f} ({f1_improvement/old_report['weighted avg']['f1-score']*100:+.1f}%)")
        print(f"    Accuracy: {acc_improvement:+.3f} ({acc_improvement/old_report['accuracy']*100:+.1f}%)")
        print(f"    High Risk Recall: {high_risk_improvement:+.3f}")
        
        # Plot
        plot_comparison(old_cm, new_cm, old_report, new_report, 'Custom CNN',
                       output_dir / 'custom_cnn_comparison.png')
        print()
    
    print(f"{'='*70}")
    print("EVALUATION COMPLETE!")
    print(f"{'='*70}")
    print(f"\nResults saved to: {output_dir}")
    print(f"  - fusion_comparison.png")
    print(f"  - custom_cnn_comparison.png")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
