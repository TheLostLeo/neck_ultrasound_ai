# Training Guide

This document explains how to use the complete training implementation for neck ultrasound AI models.

## Quick Start

### 1. Setup Environment
```bash
# Install pyenv and create environment (see docs/BUILD.md)
pyenv virtualenv 3.10.13 neck-ultrasound-ai
pyenv local neck-ultrasound-ai
pip install -r requirements.txt
```

### 2. Prepare Data
Ensure datasets are in place:
```
data/
├── carotid_segmentation/
│   ├── images/
│   └── masks/
└── carotid_plaque/
    ├── images/
    └── metadata.csv
```

Verify with:
```bash
python scripts/verify_datasets.py
```

### 3. Train Segmentation Model (U-Net)
```bash
python training/train_segmentation.py \
    --config config.yaml \
    --epochs 50 \
    --batch_size 8 \
    --patience 15
```

### 4. Train Plaque Fusion Model
```bash
python training/train_plaque_fusion.py \
    --config config.yaml \
    --epochs 50 \
    --batch_size 8 \
    --patience 15 \
    --use_focal_loss  # Optional: for class imbalance
```

## Training Features

### Segmentation (U-Net)
- **Architecture**: Full U-Net with skip connections, batch normalization
- **Loss**: Combined BCE + Dice (configurable weights)
- **Metrics**: Dice coefficient, IoU, pixel accuracy
- **Augmentation**: Horizontal flip, rotation, brightness/contrast, Gaussian noise
- **Checkpointing**: Saves best model based on validation loss
- **Early Stopping**: Stops training if no improvement for N epochs

### Plaque Fusion (Multimodal)
- **Architecture**: Image encoder (CNN) + Tabular encoder (MLP) + Fusion head
- **Loss**: Cross-entropy or Focal loss (for class imbalance)
- **Metrics**: Accuracy, F1, precision, recall, confusion matrix
- **Augmentation**: Same as segmentation for images
- **Auto-detection**: Automatically detects number of classes and tabular features

## Command Line Arguments

### Common Arguments
```bash
--config CONFIG          # Path to config.yaml (default: config.yaml)
--epochs EPOCHS          # Number of training epochs (default: 50)
--batch_size SIZE        # Batch size (default: from config)
--lr LR                  # Learning rate (default: from config)
--num_workers N          # Data loading workers (default: 4)
--train_val_split RATIO  # Train/val split (default: 0.8)
--patience N             # Early stopping patience (default: 15)
--cpu                    # Force CPU usage
```

### Fusion-Specific Arguments
```bash
--use_focal_loss         # Use Focal Loss instead of CrossEntropy
```

## Configuration (config.yaml)

The `config.yaml` file controls all training hyperparameters:

```yaml
training:
  batch_size: 8
  epochs: 50
  learning_rate: 0.0001
  
  # Segmentation specific
  segmentation:
    image_size: [256, 256]
    loss: combined
    bce_weight: 0.5
    dice_weight: 0.5
  
  # Plaque fusion specific
  plaque_fusion:
    num_classes: 3
    img_feature_dim: 128
    tab_feature_dim: 128
```

## Output Structure

After training, outputs are organized as:
```
outputs/
├── checkpoints/
│   ├── segmentation/
│   │   └── unet_segmentation_best.pth
│   └── plaque_fusion/
│       └── fusion_plaque_best.pth
└── logs/
    ├── segmentation_20241102_143022.json
    └── plaque_fusion_20241102_145133.json
```

## Monitoring Training

### Progress Bars
Training shows real-time progress:
```
Epoch 10/50
----------------------------------------------------------------------
Epoch 10 [Train]: 100%|████████| 45/45 [00:23<00:00,  1.92it/s, loss=0.2341]
Epoch 10 [Val]:   100%|████████| 12/12 [00:04<00:00,  2.67it/s, loss=0.1982]

Train - Loss: 0.2341 | Dice: 0.8523 | IoU: 0.7892
Val   - Loss: 0.1982 | Dice: 0.8901 | IoU: 0.8234
Learning rate: 9.51e-05
```

### Training Logs
Detailed metrics are saved to JSON:
```json
{
  "train": [
    {"epoch": 1, "loss": 0.4521, "dice": 0.6234, "iou": 0.5123},
    ...
  ],
  "val": [
    {"epoch": 1, "loss": 0.4012, "dice": 0.6789, "iou": 0.5678},
    ...
  ]
}
```

## GPU Training

### Enable GPU
```bash
# Install CUDA-enabled PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Training automatically uses GPU if available
python training/train_segmentation.py --config config.yaml
```

### Verify GPU
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Loading Trained Models

```python
import torch
from models.unet_carotid_segmentation import UNet

# Load model
model = UNet(in_channels=1, out_channels=1)
checkpoint = torch.load('outputs/checkpoints/segmentation/unet_segmentation_best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Check metrics
print(f"Best epoch: {checkpoint['epoch']}")
print(f"Best Dice: {checkpoint['metrics']['dice']:.4f}")
```

## Troubleshooting

### Out of Memory (OOM)
- Reduce `batch_size`: `--batch_size 4`
- Reduce image size in `config.yaml`
- Use gradient accumulation (requires code modification)

### Poor Performance
- Increase `epochs`: `--epochs 100`
- Adjust learning rate: `--lr 0.0005`
- Try different augmentation (modify `training/utils.py`)
- Use Focal Loss for class imbalance: `--use_focal_loss`

### Slow Training
- Increase `num_workers`: `--num_workers 8`
- Enable GPU (see above)
- Use mixed precision training (requires code modification)

### Data Loading Errors
- Verify dataset paths with `python scripts/verify_datasets.py`
- Check image formats (should be PNG, JPG, etc.)
- Ensure metadata.csv has correct columns

## Advanced: Resume Training

```python
# To implement: modify training scripts to accept --resume flag
# checkpoint = torch.load('path/to/checkpoint.pth')
# model.load_state_dict(checkpoint['model_state_dict'])
# optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
# start_epoch = checkpoint['epoch'] + 1
```

## Performance Benchmarks

Expected performance on sample datasets:

| Model | Dataset Size | Epochs | GPU Time | CPU Time | Dice/Acc |
|-------|-------------|--------|----------|----------|----------|
| U-Net | 500 images  | 50     | ~15 min  | ~2 hours | 0.85+    |
| Fusion| 300 samples | 50     | ~10 min  | ~1 hour  | 0.80+    |

*Times are approximate and depend on hardware*

## Next Steps

After training:
1. Evaluate on test set (implement separate test script)
2. Run inference on new images (see `inference/` directory)
3. Deploy via FastAPI or Streamlit
4. Fine-tune hyperparameters based on validation metrics
