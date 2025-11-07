#!/bin/bash
# Train all three models sequentially with 5 epochs
# Using appropriate batch sizes for GPU memory constraints

set -e  # Exit on error

echo "========================================"
echo "Training all models (5 epochs each)"
echo "========================================"

# Activate environment
source ~/.pyenv/versions/neck_ultrasound_ai/bin/activate

cd /home/thelostleo/projects/neck_ultrasound_ai

# 1. Train U-Net Segmentation (large model, needs batch_size=8)
echo ""
echo "1/3: Training U-Net Segmentation Model"
echo "----------------------------------------"
#python training/train_segmentation.py --epochs 50 --batch_size 8 --patience 15

# Clear GPU cache
python -c "import torch; torch.cuda.empty_cache()"
echo "GPU cache cleared"

# 2. Train Fusion Plaque Model (smaller, can use batch_size=32)
echo ""
echo "2/3: Training Fusion Plaque Model"
echo "----------------------------------------"
#python training/train_plaque_fusion.py --epochs 50 --batch_size 32 --patience 10

# Clear GPU cache
python -c "import torch; torch.cuda.empty_cache()"
echo "GPU cache cleared"

# 3. Train Custom CNN (medium, can use batch_size=24)
echo ""
echo "3/3: Training Custom CNN Model"
echo "----------------------------------------"
python training/train_custom_cnn.py --epochs 50 --batch_size 24 --patience 10

echo ""
echo "========================================"
echo "All models trained successfully!"
echo "========================================"
echo ""
echo "Results:"
echo "- U-Net checkpoints: outputs/checkpoints/segmentation/"
echo "- Fusion checkpoints: outputs/checkpoints/plaque_fusion/"
echo "- Custom CNN checkpoints: outputs/checkpoints/custom_cnn/"
