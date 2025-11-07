# Model Improvement Plan

## 🎯 Objectives

Based on testing, our classification models showed severe performance issues:

### Current Performance Problems:
- **Fusion Model**: F1=0.40, Accuracy=48%
  - ❌ 0% accuracy on High Risk predictions
  - ❌ Heavy bias toward Medium Risk class
  - ❌ Stopped training too early (epoch 4)

- **Custom CNN**: F1=0.37, Accuracy=40%
  - ❌ Only 21.6% recall on High Risk
  - ❌ 76.7% of predictions are Medium Risk
  - ❌ Stopped training too early (epoch 7)

- **U-Net Segmentation**: Dice=0.75, IoU=0.61
  - ✅ Performing well (Dice ≥0.7 is good for medical segmentation)
  - ✅ Can still improve to Dice ≥0.80 with longer training

---

## 🔧 5 Improvement Strategies

### 1. **Focal Loss** (α-balanced, γ=2.0)
   - **Problem**: Cross Entropy Loss treats all classes equally
   - **Solution**: Focal Loss focuses on hard-to-classify samples
   - **Formula**: `FL = -α(1-pt)^γ * log(pt)`
   - **Benefit**: Better handling of class imbalance

### 2. **Class Weights** (sklearn balanced)
   - **Problem**: Imbalanced training data (more Low/Medium than High Risk)
   - **Solution**: Compute balanced weights using `sklearn.utils.class_weight`
   - **Example**: If High Risk is 20% of data, weight = 5.0
   - **Benefit**: Model pays more attention to minority classes

### 3. **Longer Training** (100 epochs, patience=20)
   - **Problem**: Early stopping kicked in at epochs 4-7 (too soon!)
   - **Solution**: Train for 100 epochs with patience=20
   - **Benefit**: Model has time to learn complex patterns

### 4. **Enhanced Data Augmentation**
   - **Current**: Basic horizontal flip + rotation
   - **Enhanced**: 
     - Vertical flip (0.3)
     - Color jitter (brightness, contrast, saturation)
     - Affine transformations (translate, scale)
     - Larger rotation angles
   - **Benefit**: Better generalization from limited data

### 5. **Stratified Sampling** (WeightedRandomSampler)
   - **Problem**: Random batches may be imbalanced
   - **Solution**: Each batch has balanced representation of all classes
   - **Implementation**: `torch.utils.data.WeightedRandomSampler`
   - **Benefit**: Consistent class exposure during training

---

## 📋 Implementation Status

### ✅ Completed:
1. Created `train_plaque_fusion_improved.py` (all 5 improvements)
2. Created `train_custom_cnn_improved.py` (all 5 improvements)
3. Updated `retrain_with_improvements.sh` (trains all 3 models)
4. Created `evaluate_improvements.py` (old vs new comparison)

### 🚀 Ready to Execute:
```bash
# Retrain ALL 3 models with improvements
bash scripts/retrain_with_improvements.sh
```

This will:
1. Retrain U-Net (120 epochs) → Target: Dice ≥ 0.80
2. Retrain Fusion (100 epochs, all improvements) → Target: F1 ≥ 0.60
3. Retrain Custom CNN (100 epochs, all improvements) → Target: F1 ≥ 0.55

Expected training time: **2-3 hours** (depends on GPU)

---

## 📊 Expected Results

### Target Performance:

| Model | Current | Target | Improvement |
|-------|---------|--------|-------------|
| U-Net Segmentation | Dice=0.75 | Dice≥0.80 | +6.7% |
| Fusion Classification | F1=0.40 | F1≥0.60 | +50% |
| Custom CNN | F1=0.37 | F1≥0.55 | +48% |

### Key Metrics to Watch:
- **High Risk Recall**: Currently 0-21%, target ≥50%
- **Confusion Matrix**: Should show diagonal dominance
- **Training Epochs**: Should converge around epoch 20-40 (vs previous 4-7)

---

## 🧪 Testing After Retraining

### 1. Automated Evaluation:
```bash
python scripts/evaluate_improvements.py
```

This generates:
- Side-by-side confusion matrices
- Performance comparison tables
- Improvement percentage calculations
- Visualization plots saved to `outputs/evaluation/`

### 2. Web App Testing:
```bash
streamlit run webapp/app_streamlit.py
```

Test with these ground truth images:
- **Low Risk**: `data/carotid_plaque/images/202201121748100022VAS_slice_1080.png`
- **Medium Risk**: `data/carotid_plaque/images/202201121748100022VAS_slice_1176.png`
- **High Risk**: `data/carotid_plaque/images/202201121748100022VAS_slice_1069.png`

Expected behavior:
- ✅ Predictions should match ground truth labels
- ✅ Confidence scores should be more distributed (not 100% Low Risk)
- ✅ High Risk images should actually be predicted as High Risk

---

## 📁 File Structure

### New Files Created:
```
training/
├── train_plaque_fusion_improved.py      # Fusion with all improvements
└── train_custom_cnn_improved.py         # Custom CNN with all improvements

scripts/
├── retrain_with_improvements.sh         # Automated retraining
└── evaluate_improvements.py             # Old vs new comparison

outputs/
├── checkpoints/
│   ├── plaque_fusion_improved/          # New Fusion checkpoints
│   ├── custom_cnn_improved/             # New Custom CNN checkpoints
│   └── segmentation/                    # U-Net checkpoints
├── logs/
│   ├── plaque_fusion_improved_training.log
│   └── custom_cnn_improved_training.log
└── evaluation/
    ├── fusion_comparison.png
    └── custom_cnn_comparison.png
```

---

## 🎬 Next Steps

### Immediate (Now):
1. Run retraining script: `bash scripts/retrain_with_improvements.sh`
2. Monitor GPU usage: `watch -n 1 nvidia-smi`
3. Check logs periodically: `tail -f outputs/logs/*_improved_training.log`

### After Training:
1. Run evaluation: `python scripts/evaluate_improvements.py`
2. Test in web app with ground truth images
3. Compare confusion matrices (old vs new)
4. Document final performance

### Future Enhancements:
- Ensemble methods (combine Fusion + Custom CNN)
- Attention mechanisms for better feature extraction
- Active learning for difficult cases
- Model interpretability (GradCAM for risk visualization)

---

## ⚠️ Important Notes

### Training Expectations:
- GPU memory usage: ~2-3GB (should fit on RTX 2050)
- First epoch will be slower (data loading initialization)
- Validation every epoch (will see progress bars)
- Best models auto-saved to `outputs/checkpoints/*_improved/`

### Troubleshooting:
- If OOM error → reduce batch size in script
- If training too slow → reduce num_workers
- If validation loss plateaus early → check for data leakage

### Success Criteria:
✅ Training completes without errors
✅ Validation loss decreases smoothly
✅ High Risk recall improves from 0% to ≥50%
✅ Confusion matrix shows better diagonal pattern
✅ Web app predictions match ground truth

---

## 📈 Monitoring Progress

### Watch Training Logs:
```bash
# Fusion model
tail -f outputs/logs/plaque_fusion_improved_training.log

# Custom CNN
tail -f outputs/logs/custom_cnn_improved_training.log
```

### Check GPU Usage:
```bash
watch -n 1 nvidia-smi
```

### Expected Log Output:
```
Epoch 1/100
  Train - Loss: 1.2456, Acc: 35.23%, F1: 0.2134
  Val   - Loss: 1.1234, Acc: 40.12%, F1: 0.3456
  ✓ New best model saved! (F1: 0.3456)

Epoch 20/100
  Train - Loss: 0.8234, Acc: 62.45%, F1: 0.5789
  Val   - Loss: 0.7654, Acc: 65.12%, F1: 0.6234
  ✓ New best model saved! (F1: 0.6234)
```

---

**Ready to start? Run:** `bash scripts/retrain_with_improvements.sh` 🚀
