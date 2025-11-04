# Quick Reference

## 🚀 Common Commands

### Setup (One-time)
```bash
# 1. Create environment
pyenv virtualenv 3.10.13 neck-ultrasound-ai
pyenv local neck-ultrasound-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Test implementation
python scripts/test_implementation.py
```

### Dataset Management
```bash
# Verify datasets are in place
python scripts/verify_datasets.py

# Expected structure:
# data/carotid_segmentation/images/
# data/carotid_segmentation/masks/
# data/carotid_plaque/images/
# data/carotid_plaque/metadata.csv
```

### Training

#### U-Net Segmentation
```bash
# Basic training (uses config.yaml defaults)
python training/train_segmentation.py --epochs 50

# Custom parameters
python training/train_segmentation.py \
    --epochs 100 \
    --batch_size 16 \
    --lr 0.0005 \
    --patience 20

# CPU only (if no GPU)
python training/train_segmentation.py --epochs 50 --cpu
```

#### Fusion Plaque Classification
```bash
# Basic training
python training/train_plaque_fusion.py --epochs 50

# With Focal Loss (for class imbalance)
python training/train_plaque_fusion.py \
    --epochs 50 \
    --use_focal_loss

# Custom parameters
python training/train_plaque_fusion.py \
    --epochs 100 \
    --batch_size 16 \
    --lr 0.0005 \
    --patience 20 \
    --use_focal_loss
```

### Web Apps
```bash
# FastAPI (REST API)
uvicorn webapp.app_fastapi:app --reload --port 8000

# Streamlit (UI)
streamlit run webapp/app_streamlit.py
```

### GPU Setup
```bash
# Install CUDA PyTorch (adjust for your CUDA version)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Verify GPU is available
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

## 📁 Important Files

| File | Purpose |
|------|---------|
| `config.yaml` | Training hyperparameters, paths |
| `requirements.txt` | Python dependencies |
| `outputs/checkpoints/*/` | Trained model weights |
| `outputs/logs/` | Training metrics (JSON) |

## 🔧 Configuration Quick Edit

Open `config.yaml` and modify:

```yaml
training:
  batch_size: 8      # ← Change batch size
  epochs: 50         # ← Change number of epochs
  learning_rate: 0.0001  # ← Change learning rate
  
  segmentation:
    image_size: [256, 256]  # ← Change image size
    bce_weight: 0.5         # ← Adjust loss weights
    dice_weight: 0.5
  
  plaque_fusion:
    num_classes: 3          # ← Number of risk classes
    use_focal_loss: false   # ← true for class imbalance
```

## 📊 Check Training Results

```bash
# View training log (replace TIMESTAMP)
cat outputs/logs/segmentation_TIMESTAMP.json

# Load best checkpoint in Python
python
>>> import torch
>>> ckpt = torch.load('outputs/checkpoints/segmentation/unet_segmentation_best.pth')
>>> print(f"Best epoch: {ckpt['epoch']}")
>>> print(f"Metrics: {ckpt['metrics']}")
```

## 🐛 Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'torch'` | Activate venv: `pyenv local neck-ultrasound-ai` |
| CUDA out of memory | Reduce `--batch_size 4` |
| Slow training | Use GPU or increase `--num_workers 8` |
| Poor Dice/accuracy | More epochs, try Focal Loss, check data quality |
| Early stopping too soon | Increase `--patience 20` |

## 📚 Documentation

- **Setup**: `docs/BUILD.md`
- **Training Details**: `docs/TRAINING.md`
- **Implementation Summary**: `IMPLEMENTATION_SUMMARY.md`
- **Project Overview**: `README.md`

## ⚡ Fastest Path to First Results

```bash
# 1. Install (5 min)
pyenv local neck-ultrasound-ai
pip install -r requirements.txt

# 2. Test (30 sec)
python scripts/test_implementation.py

# 3. Verify data (10 sec)
python scripts/verify_datasets.py

# 4. Train (15 min on GPU, 2 hours on CPU)
python training/train_segmentation.py --epochs 50
```

## 🎯 Training Targets

Aim for these metrics:

| Metric | Target | Task |
|--------|--------|------|
| Dice | >0.85 | Segmentation |
| IoU | >0.75 | Segmentation |
| Accuracy | >0.80 | Classification |
| F1 | >0.75 | Classification |

Lower is OK for initial runs; iterate to improve!

## 💡 Tips

- Start with **small epochs** (5-10) to verify pipeline works
- Use **GPU** for faster training (20x speedup)
- Monitor **val_loss** to detect overfitting
- Save **intermediate checkpoints** for long runs
- **Visualize** predictions to debug poor metrics

---

**Ready?** Run: `python scripts/test_implementation.py` ✨
