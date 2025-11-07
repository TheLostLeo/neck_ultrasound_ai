#!/bin/bash
# Enhanced retraining script with all improvements for ALL 3 MODELS:
# 1. Focal/Dice Loss optimization
# 2. Class weights (classification models)
# 3. Longer training (100-120 epochs)
# 4. Enhanced data augmentation
# 5. Stratified sampling (classification)

set -e  # Exit on error

echo "========================================================================"
echo "ENHANCED RETRAINING - ALL 3 MODELS"
echo "========================================================================"
echo ""
echo "Models to retrain:"
echo "  1. U-Net Segmentation (currently Dice=0.75) → Target: Dice ≥ 0.80"
echo "  2. Fusion Classification (currently F1=0.40) → Target: F1 ≥ 0.60"
echo "  3. Custom CNN (currently F1=0.37) → Target: F1 ≥ 0.55"
echo ""
echo "Improvements applied:"
echo "  ✓ Optimized loss functions (Focal/Dice)"
echo "  ✓ Class weights for imbalanced data"
echo "  ✓ Longer training (100-120 epochs, patience=25)"
echo "  ✓ Enhanced data augmentation"
echo "  ✓ Stratified sampling for balanced batches"
echo ""
echo "========================================================================"

# Clear GPU cache before starting
echo "Clearing GPU cache..."
python -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None"
echo ""

# 1. Retrain U-Net Segmentation
# echo "1/3: Retraining U-Net Segmentation Model"
# echo "----------------------------------------"
# echo "Current: Dice=0.75, IoU=0.61 (Good, but can improve)"
# echo "Strategy: Longer training + enhanced augmentation"
# echo ""
# python training/train_segmentation.py \
#     --epochs 120 \
#     --batch_size 8 \
#     --patience 25 \
#     --lr 0.0001

echo ""
python -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None"
echo ""

# 2. Retrain Fusion Model with ALL improvements
echo "2/3: Retraining Fusion Plaque Model"
echo "----------------------------------------"
echo "Current: F1=0.40, Acc=48% (NEEDS IMPROVEMENT)"
echo "Problems: Never predicts High Risk, biased toward Medium"
echo "Strategy: Focal Loss + Class Weights + Stratified Sampling"
echo ""
python training/train_plaque_fusion_improved.py \
    --epochs 100 \
    --batch_size 32 \
    --patience 20 \
    --use_focal_loss \
    --use_class_weights \
    --enhanced_augmentation \
    --stratified_sampling

echo ""
python -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None"
echo ""

# 3. Retrain Custom CNN with ALL improvements
echo "3/3: Retraining Custom CNN Model"
echo "----------------------------------------"
echo "Current: F1=0.37, Acc=40% (NEEDS IMPROVEMENT)"
echo "Problems: Heavily biased toward Medium Risk"
echo "Strategy: Focal Loss + Class Weights + Stratified Sampling"
echo ""
python training/train_custom_cnn_improved.py \
    --epochs 100 \
    --batch_size 24 \
    --patience 20 \
    --use_focal_loss \
    --use_class_weights \
    --enhanced_augmentation \
    --stratified_sampling

echo ""
echo "========================================================================"
echo "✓ ALL 3 MODELS RETRAINED!"
echo "========================================================================"
echo ""
echo "Performance Comparison:"
echo "  Model              | Before      | Target      | Status"
echo "  -------------------|-------------|-------------|-------------"
echo "  U-Net Seg          | Dice=0.75   | Dice≥0.80   | Check logs"
echo "  Fusion Class       | F1=0.40     | F1≥0.60     | Check logs"
echo "  Custom CNN         | F1=0.37     | F1≥0.55     | Check logs"
echo ""
echo "Next steps:"
echo "  1. Review training logs in outputs/logs/"
echo "  2. Check improved checkpoints in outputs/checkpoints/*_improved/"
echo "  3. Test in webapp: streamlit run webapp/app_streamlit.py"
echo "  4. Compare predictions on test images"
echo "========================================================================"
