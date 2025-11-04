# neck_ultrasound_ai

**Production-ready deep learning system for automated neck ultrasound analysis**

Combines multiple AI models (segmentation, multimodal classification, and explainability) for:
- 🔬 Carotid artery segmentation (U-Net)
- 🩺 Plaque risk prediction with fusion of images + clinical data (CNN + MLP)
- 📊 Custom CNN baseline for comparison
- 🔍 Grad-CAM explainability

---

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Install pyenv and create environment
pyenv virtualenv 3.10.13 neck-ultrasound-ai
pyenv local neck-ultrasound-ai
pip install -r requirements.txt
```

### 2. Prepare Datasets
Place your datasets in:
```
data/
├── carotid_segmentation/
│   ├── images/
│   └── masks/
└── carotid_plaque/
    ├── images/
    └── metadata.csv
```

Verify:
```bash
python scripts/verify_datasets.py
```

### 3. Test Implementation
```bash
python scripts/test_implementation.py
```

### 4. Train Models
```bash
# U-Net segmentation
python training/train_segmentation.py --epochs 50

# Fusion plaque classification  
python training/train_plaque_fusion.py --epochs 50
```

### 5. Run Web Apps
```bash
# FastAPI backend
uvicorn webapp.app_fastapi:app --reload

# Streamlit UI
streamlit run webapp/app_streamlit.py
```

---

## 📁 Project Structure

```
neck_ultrasound_ai/
│
├── data/                           # Datasets
│   ├── carotid_segmentation/       # Momot dataset
│   ├── carotid_plaque/            # Kaggle dataset  
│   └── processed/                 # Preprocessed data
│
├── models/                         # Model definitions
│   ├── unet_carotid_segmentation.py    # Full U-Net with skip connections
│   ├── fusion_plaque_model.py         # Multimodal CNN + MLP fusion
│   ├── cnn_custom_model.py            # Baseline CNN
│   ├── gradcam_utils.py               # Explainability
│   └── __init__.py
│
├── training/                       # Training infrastructure
│   ├── train_segmentation.py      # U-Net trainer
│   ├── train_plaque_fusion.py     # Fusion trainer
│   ├── utils.py                   # Data loaders + augmentation
│   ├── losses.py                  # Dice, IoU, Focal losses
│   └── training_utils.py          # Checkpointing, early stopping
│
├── inference/                      # Inference pipelines
│   ├── inference_pipeline.py      # Unified multimodal inference
│   ├── inference_custom_cnn.py    # Custom CNN inference
│   ├── inference_compare.py       # Model comparison
│   ├── preprocess.py              # Image preprocessing
│   └── postprocess.py             # Mask overlay, cropping
│
├── webapp/                         # Web interfaces
│   ├── app_streamlit.py           # Interactive UI
│   ├── app_fastapi.py             # REST API
│   └── utils.py
│
├── scripts/                        # Utilities
│   ├── verify_datasets.py         # Dataset validation
│   └── test_implementation.py     # Model tests
│
├── docs/                          # Documentation
│   ├── BUILD.md                   # Setup guide
│   └── TRAINING.md                # Training guide
│
├── outputs/                       # Generated artifacts
│   ├── checkpoints/              # Model weights
│   └── logs/                     # Training logs
│
├── config.yaml                    # Configuration
├── requirements.txt              # Dependencies
├── Dockerfile                    # Container
└── README.md                     # This file
```

---

## 🧠 Models

### U-Net (Carotid Segmentation)
- **Architecture**: Encoder-decoder with skip connections, batch normalization
- **Loss**: Combined BCE + Dice
- **Metrics**: Dice coefficient, IoU, pixel accuracy
- **Input**: Grayscale ultrasound (256×256)
- **Output**: Binary segmentation mask

### Fusion Model (Plaque Risk)
- **Architecture**: 
  - Image encoder: 4-block CNN → 128-dim features
  - Tabular encoder: MLP → 128-dim features
  - Fusion head: Combined → 3-class classification
- **Loss**: Cross-entropy or Focal loss
- **Metrics**: Accuracy, F1, precision, recall, confusion matrix
- **Input**: Image (256×256) + clinical features
- **Output**: Risk class (Low/Moderate/High)

### Custom CNN (Baseline)
- **Architecture**: Lightweight 2-block CNN
- **Purpose**: Comparison baseline
- **Input**: Grayscale ultrasound (256×256)
- **Output**: Binary classification

---

## 🎯 Training Features

✅ **Data Loading**
- Automatic image/mask pairing
- Train/val splitting
- Multi-worker data loading
- Tabular feature auto-detection

✅ **Augmentation**
- Horizontal flip
- Random rotation (±10°)
- Brightness/contrast adjustment
- Gaussian noise

✅ **Optimization**
- Combined BCE + Dice loss for segmentation
- Focal loss for class imbalance
- Adam optimizer with weight decay
- Cosine annealing LR schedule

✅ **Training Management**
- Model checkpointing (save best)
- Early stopping
- Progress bars (tqdm)
- JSON logging
- Comprehensive metrics tracking

✅ **Metrics**
- Segmentation: Dice, IoU, pixel accuracy
- Classification: Accuracy, F1, precision, recall, confusion matrix

---

## 📊 Datasets

### 1. Carotid Segmentation (Momot)
- **Source**: [Mendeley Data](https://data.mendeley.com/datasets/d4xt63mgjm/1)
- **Task**: Segment common carotid artery
- **Format**: 2D grayscale + binary masks

### 2. Carotid Plaque (Kaggle)
- **Source**: [Kaggle](https://www.kaggle.com/datasets/orvile/carotid-ultrasound-images)
- **Task**: Predict plaque risk
- **Format**: Images + patient metadata CSV

---

## 🔧 Configuration

Edit `config.yaml` to customize:

```yaml
training:
  batch_size: 8
  epochs: 50
  learning_rate: 0.0001
  
  segmentation:
    image_size: [256, 256]
    loss: combined
    bce_weight: 0.5
    dice_weight: 0.5
  
  plaque_fusion:
    num_classes: 3
    use_focal_loss: false
```

---

## 📝 Documentation

- **[BUILD.md](docs/BUILD.md)**: Complete setup guide with pyenv
- **[TRAINING.md](docs/TRAINING.md)**: Detailed training instructions, troubleshooting

---

## 🐳 Docker

```bash
docker build -t neck-ultrasound-ai .
docker run -p 8000:8000 neck-ultrasound-ai
```

---

## 🧪 Testing

Run implementation tests:
```bash
python scripts/test_implementation.py
```

This verifies:
- ✅ Model architectures work
- ✅ Forward passes complete
- ✅ Loss functions compute correctly
- ✅ Metrics track properly
- ✅ Checkpointing saves/loads

---

## 📈 Expected Performance

| Model | Metric | Target |
|-------|--------|--------|
| U-Net | Dice | >0.85 |
| U-Net | IoU | >0.75 |
| Fusion | Accuracy | >0.80 |
| Fusion | F1 | >0.75 |

*Results depend on dataset quality and size*

---

## 🛠️ Advanced Usage

### Resume Training
```python
# Load checkpoint and continue training
checkpoint = torch.load('outputs/checkpoints/segmentation/unet_segmentation_best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
start_epoch = checkpoint['epoch'] + 1
```

### GPU Training
```bash
# Install CUDA PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Training auto-detects GPU
python training/train_segmentation.py --epochs 50
```

### Custom Augmentation
Edit `training/utils.py` → `AugmentationPipeline.get_train_transforms()`

---

## 🤝 Contributing

This is a production-ready skeleton. To extend:

1. Add more datasets to `data/`
2. Implement new models in `models/`
3. Create new training scripts in `training/`
4. Wire inference in `inference/`
5. Update web UIs in `webapp/`

---

## 📄 License

This project structure is open for research and development.

---

## 🙏 Acknowledgments

Datasets:
- Carotid Segmentation: Momot et al., Mendeley Data
- Carotid Plaque: Kaggle community
- Implementation: Production-ready PyTorch best practices

---

## 🐛 Troubleshooting

**Import errors**: Ensure venv is active and deps installed  
**OOM errors**: Reduce `batch_size` in config  
**Slow training**: Enable GPU or increase `num_workers`  
**Poor metrics**: Try Focal loss, adjust learning rate, add more data  

See [TRAINING.md](docs/TRAINING.md) for detailed troubleshooting.

---

**Status**: ✅ Implementation complete and tested  
**Next**: Prepare datasets → Train models → Deploy