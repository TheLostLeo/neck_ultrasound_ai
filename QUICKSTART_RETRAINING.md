# 🚀 Quick Start Guide - Model Retraining

## Current Situation
- ❌ Classification models heavily biased (never predict High Risk correctly)
- ✅ Segmentation model performing well but can improve
- 🎯 Goal: Fix class imbalance and improve all models

## What's Been Prepared

### 1. Enhanced Training Scripts
- ✅ `training/train_plaque_fusion_improved.py` - Fusion with 5 improvements
- ✅ `training/train_custom_cnn_improved.py` - Custom CNN with 5 improvements
- ✅ Existing `training/train_segmentation.py` - U-Net training

### 2. Automation Scripts
- ✅ `scripts/retrain_with_improvements.sh` - Runs all 3 trainings sequentially
- ✅ `scripts/evaluate_improvements.py` - Compares old vs new models

### 3. Documentation
- ✅ `IMPROVEMENT_PLAN.md` - Full technical details

---

## Execute Retraining (ONE COMMAND!)

```bash
bash scripts/retrain_with_improvements.sh
```

**This will:**
1. Train U-Net (120 epochs, ~30-40 min)
2. Train Fusion (100 epochs with all improvements, ~40-50 min)
3. Train Custom CNN (100 epochs with all improvements, ~40-50 min)

**Total time: ~2-3 hours**

---

## Monitor Progress

### Option 1: Watch GPU
```bash
watch -n 1 nvidia-smi
```

### Option 2: Watch Logs (in new terminal)
```bash
# U-Net
tail -f outputs/logs/segmentation_training.log

# Fusion
tail -f outputs/logs/plaque_fusion_improved_training.log

# Custom CNN
tail -f outputs/logs/custom_cnn_improved_training.log
```

---

## After Training Completes

### 1. Evaluate Improvements
```bash
python scripts/evaluate_improvements.py
```

**Output:**
- Confusion matrices comparison (old vs new)
- Performance metrics (F1, Accuracy, Recall per class)
- Improvement percentages
- Saved plots: `outputs/evaluation/`

### 2. Test in Web App
```bash
streamlit run webapp/app_streamlit.py
```

**Test with these images:**
- Low Risk: `data/carotid_plaque/images/202201121748100022VAS_slice_1080.png`
- Medium Risk: `data/carotid_plaque/images/202201121748100022VAS_slice_1176.png`
- High Risk: `data/carotid_plaque/images/202201121748100022VAS_slice_1069.png`

**Expected:**
- ✅ Predictions should now match ground truth
- ✅ High Risk images correctly classified
- ✅ Confidence scores more distributed

---

## Expected Improvements

| Model | Before | After (Target) |
|-------|--------|----------------|
| U-Net | Dice=0.75 | Dice≥0.80 |
| Fusion | F1=0.40, High Risk Recall=0% | F1≥0.60, High Risk Recall≥50% |
| Custom CNN | F1=0.37, High Risk Recall=21% | F1≥0.55, High Risk Recall≥50% |

---

## Troubleshooting

### If OOM (Out of Memory):
Edit the training scripts and reduce batch size:
- Fusion: Change `--batch_size 32` → `--batch_size 16`
- Custom CNN: Change `--batch_size 24` → `--batch_size 12`

### If Training Too Slow:
- Normal: First epoch is slower (data loading)
- GPU should be at ~80-95% utilization
- Each epoch should take 1-2 minutes

### If Models Still Perform Poorly:
- Check logs for convergence
- Verify training completed (not interrupted)
- Ensure new checkpoints exist in `outputs/checkpoints/*_improved/`

---

## Success Criteria

✅ Training completes all 100-120 epochs (or early stop at epoch 20+)
✅ Validation F1 score increases above 0.60
✅ Confusion matrix shows diagonal pattern (not all Medium Risk)
✅ Web app predictions match ground truth labels
✅ High Risk images actually predicted as High Risk

---

## Ready to Start?

```bash
# Make script executable
chmod +x scripts/retrain_with_improvements.sh

# Run it!
bash scripts/retrain_with_improvements.sh
```

**Then go get coffee ☕ - this will take 2-3 hours!**

---

*For full technical details, see: `IMPROVEMENT_PLAN.md`*
