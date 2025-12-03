# Neck Ultrasound AI

## Title

Neck Ultrasound AI — Carotid Plaque Risk Classification and Carotid Artery Segmentation

## Abstract

This project develops and evaluates deep learning models for two tasks on neck ultrasound data: (1) classification of carotid plaque risk categories (Low / Medium / High) using a Fusion model (image + tabular data) and a Custom CNN; and (2) segmentation of carotid artery structures using a U-Net. Models were trained with improvements including Focal Loss, class weighting, stratified sampling, and stronger augmentation. This report summarizes architecture, methodology, datasets, results (metrics, confusion matrices, sample outputs), and includes instructions to reproduce evaluation artifacts.

## Overview

- Data:
  - Classification: 500 labeled ultrasound images with tabular metadata (age, blood_pressure, cholesterol, bmi). Metadata file: `data/carotid_plaque/metadata.csv`.
  - Segmentation: 1,100 image/mask pairs under `data/carotid_segmentation/images` and `data/carotid_segmentation/masks`.
- Models:
  - Fusion classifier: image encoder + tabular encoder fused and trained for 3-class risk classification.
  - Custom CNN: image-only CNN baseline.
  - U-Net: segmentation model trained to predict artery masks.
- Artifacts:
  - Logs: `outputs/logs/` (per-run JSON metric logs)
  - Checkpoints: `outputs/checkpoints/`
  - Evaluations: `outputs/evaluation/` (comparison images, confusion matrices)
  - Summary: `outputs/summary_metrics.json`

## Methodology

- Preprocessing: images normalized and resized; segmentation masks encoded as binary masks. Tabular fields were standardized and concatenated to image features for the Fusion model.
- Losses:
  - Classification: Focal Loss or class-weighted CrossEntropy (used to reduce class bias).
  - Segmentation: combination of Dice loss and BCE.
- Sampling: stratified sampling / WeightedRandomSampler used during training to balance classes.
- Optimization: Adam-based optimizers, learning-rate scheduling (ReduceLROnPlateau / cosine schedule in some scripts), and early stopping based on validation F1 (classification) or Dice (segmentation).

## Architecture / Block diagram

High-level blocks:

Image input -> Image encoder (CNN) --+
                                    +--> Fusion head --> Softmax (3-way risk)
Tabular input -> Tabular encoder --->+

Segmentation: Image input -> U-Net encoder-decoder -> Sigmoid -> binary mask

Files:
- Fusion model code: `models/fusion_plaque_model.py` (or similar location in the repo).
- Custom CNN: `models/cnn_custom_model.py`.
- UNet segmentation: `models/unet_carotid_segmentation.py`.

## Detailed results

Below are the consolidated best-validation metrics pulled from `outputs/summary_metrics.json` (generated automatically after runs). You can find the raw per-epoch logs in `outputs/logs/` if you need epoch-by-epoch traces.

### Fusion classifier (best improved run)

- Best validation epoch: 13
- Best validation F1: 0.4140
- Best validation accuracy: 0.410
- Best validation loss: 0.4867
- Confusion matrix (validation) — rows=true, cols=predicted (Low,Medium,High):

```
[[14, 12, 7],
 [9, 11, 9],
 [9, 13, 16]]
```

Checkpoint (best): `outputs/checkpoints/plaque_fusion_improved/fusion_plaque_improved_best.pth`
Run log: `outputs/logs/fusion_plaque_improved_20251107_005758.json`

If you want to visualize this matrix as a PNG, run:

```bash
python3 scripts/make_confusion_matrices.py
```

(The script will try to read `outputs/summary_metrics.json` and save `outputs/evaluation/fusion_confusion_matrix.png`.)

### Custom CNN (best improved run)

- Best validation epoch: 7
- Best validation F1: 0.3690
- Best validation accuracy: 0.40
- Best validation loss: 1.1035
- Confusion matrix (validation) — rows=true, cols=predicted (Low,Medium,High):

```
[[9, 17, 7],
 [3, 23, 4],
 [9, 20, 8]]
```

Checkpoint: `outputs/checkpoints/custom_cnn_improved/custom_cnn_improved_best.pth`
Evaluation comparison image: `outputs/evaluation/custom_cnn_comparison.png`

### Segmentation (U-Net)

- Best validation epoch: 111
- Best validation Dice: 0.8051
- Best validation IoU: 0.6783
- Pixel accuracy: 0.9916
- Validation loss: 0.1223

Checkpoint(s): `outputs/checkpoints/segmentation/` (see directory for specific files)

Note: we do not currently store a full pixel-wise confusion matrix in `outputs/summary_metrics.json`. The `scripts/make_confusion_matrices.py` script can be extended to perform inference on the segmentation validation set and produce a pixel-wise 2x2 confusion matrix (background vs. foreground) and per-class summaries. See the instructions below.

### Available evaluation images

- `outputs/evaluation/custom_cnn_comparison.png` — comparison of predictions from the custom CNN (existing).
- If you run `python3 scripts/make_confusion_matrices.py` (after installing dependencies) it will create:
  - `outputs/evaluation/fusion_confusion_matrix.png`
  - `outputs/evaluation/fusion_confusion_matrix.npy` / `.json`
  - a segmentation placeholder file if pixel-wise data isn't available (`segmentation_confusion_matrix_placeholder.png`).

## Graphs and Plots

Per-epoch loss/metric plots are available in the run logs directory as JSON. To generate epoch plots, you can use the `training` plotting utilities or a small script to read `outputs/logs/<run>.json` and plot train/val curves with matplotlib.

Example: simple plot command (from repo root):

```bash
python3 - <<'PY'
import json
from pathlib import Path
import matplotlib.pyplot as plt
data = json.load(open('outputs/logs/fusion_plaque_improved_20251107_005758.json'))
# implement plotting of data['history'] or similar depending on log structure
PY
```

## Output screenshots

Preview images and evaluation artifacts:

![Custom CNN comparison](outputs/evaluation/custom_cnn_comparison.png)

If you generate the confusion matrix PNGs they will appear under `outputs/evaluation/` and can be embedded similarly.

## Conclusion

The segmentation model reached a solid Dice (~0.80), indicating good overlap with manual masks given the dataset. Classification gains with the Fusion model were modest (best validation F1 ~0.414) compared to baseline; class imbalance and ambiguous cases likely limit higher F1 scores.

Next steps to improve classification performance:
- Larger or more balanced dataset, or targeted data augmentation for under-represented classes.
- Hyperparameter sweeps (learning rate, weight decay, focal loss gamma/alpha).
- Ensemble the Fusion and custom CNN models.
- Calibrate thresholds per-class and optimize for the F1 you need (macro vs. weighted).

## How to regenerate confusion matrices and evaluation artifacts

1) Ensure Python dependencies are installed. Recommended minimal set (run from the repository root):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy matplotlib
```

2) Run the confusion matrix script:

```bash
python3 scripts/make_confusion_matrices.py
```

3) Check `outputs/evaluation/` for PNG and `.npy/.json` files.

If you want me to run these steps here and embed the generated PNGs into the report automatically, I can attempt to run them (I may need you to allow installing the Python packages in this environment).

## GitHub Link

https://github.com/TheLostLeo/neck_ultrasound_ai

---

Generated on: 2025-11-10
