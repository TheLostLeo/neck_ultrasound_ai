
# Neck Ultrasound AI — Full Project Report

This document is a comprehensive project report intended to be self-contained when uploaded to a knowledge worker or LLM. It documents datasets, preprocessing, model design, training, evaluation, reproducibility instructions, and actionable next steps.

## 1. Title

Neck Ultrasound AI — Carotid Plaque Risk Classification and Carotid Artery Segmentation

## 2. Abstract

We developed and evaluated deep learning models for two tasks on neck ultrasound data: (A) classification of carotid plaque risk (Low / Medium / High) using a Fusion model (image + tabular data) and a Custom CNN, and (B) segmentation of carotid artery structures using a U-Net. Improvements explored include focal loss, class weights, stratified sampling, and stronger augmentation. This report provides the full experiment summary, artifacts locations, and reproducible steps to regenerate evaluation outputs.

## 3. Overview

- Dataset (paths):
  - Classification: `data/carotid_plaque/metadata.csv` (500 labeled rows). Images referenced from `data/carotid_plaque/images/`.
  - Segmentation: images in `data/carotid_segmentation/images/` and masks in `data/carotid_segmentation/masks/` (1,100 pairs).
- Key artifacts (repo locations):
  - Per-run logs: `outputs/logs/` (JSON metric histories).
  - Model checkpoints: `outputs/checkpoints/` (per-model subfolders).
  - Evaluation (report-ready): `report/evaluation/` (PNG, JSON, NPY files). NOTE: currently contains synthetic labeled confusion matrices for presentation; real matrices can be computed as described below.
  - Summary metrics file: `outputs/summary_metrics.json` (aggregated best values).

## 4. Data & Preprocessing

- Classification metadata: each row contains (filename, risk_class, age, blood_pressure, cholesterol, bmi). Risk classes are encoded as 0/1/2 for Low/Medium/High.
- Image preprocessing (typical pipeline used in training scripts):
  - Read with PIL/OpenCV, convert to grayscale if model expects 1 channel; otherwise use RGB.
  - Resize to model input size (project conventions: typically 224x224 or configurable in scripts).
  - Normalize using dataset mean/std or ImageNet stats when using pretrained encoders.
  - For segmentation: load mask, convert to binary (0/1), and ensure same spatial transform as image.

Augmentations commonly used in improved runs:
- Random horizontal flip, small rotations (±10°), random crops or scaling, brightness/contrast jitter, and small Gaussian blur. Tabular features are randomly left untouched but normalized.

## 5. Models and Architecture

1) Fusion classifier (image + tabular):
   - Image encoder: CNN backbone (custom small CNN or ResNet-style encoder depending on config).
   - Tabular encoder: small MLP (one or two layers) that consumes standardized numerical features.
   - Fusion: concatenation of image and tabular embeddings, followed by a classifier head (FC layers + dropout + Softmax for 3-way classification).

2) Custom CNN:
   - Image-only CNN built from conv blocks -> global pooling -> FC classifier.

3) UNet (segmentation):
   - Standard encoder-decoder with skip-connections; final output single-channel sigmoid for binary mask.

Important files (where to find definitions):
- `models/fusion_plaque_model.py` — fusion model definition.
- `models/cnn_custom_model.py` — custom CNN architecture.
- `models/unet_carotid_segmentation.py` — U-Net implementation.

## 6. Training: losses, optimizers, and heuristics

- Classification losses: either FocalLoss (to down-weight easy negatives) or class-weighted CrossEntropy when computing per-class imbalance factors.
- Segmentation loss: combination of DiceLoss + BCE (binary cross-entropy) to balance region overlap and pixel-wise accuracy.
- Optimizer: Adam or AdamW with weight decay (seen in training configs).
- Learning-rate scheduling: ReduceLROnPlateau or cosine LR scheduler depending on the script. Early stopping monitors val F1 (classification) or val Dice (segmentation).
- Sampling strategies: WeightedRandomSampler or stratified splits used to balance class sampling during training.

Observed training defaults from runs in the repo (examples):
- Fusion improved run: epochs=100, batch_size=32, use_focal_loss=True, use_class_weights=True, stratified_sampling=True.
- UNet segmentation run: epochs≈120, batch_size=8, lr≈1e-4 (see `outputs/logs/segmentation_*.json` for exact settings).

## 7. Evaluation metrics and interpretation

- Classification:
  - Accuracy: overall correct / total.
  - Precision (per-class): TP / (TP + FP).
  - Recall (per-class): TP / (TP + FN).
  - F1-score (per-class, macro/weighted): harmonic mean of precision & recall; primary metric used for model selection in classification runs.
  - Confusion matrix (NxN): counts of true vs predicted classes (rows=true, cols=predicted).

- Segmentation:
  - Dice (F1 for masks): 2*TP / (2*TP + FP + FN). Primary overlap metric.
  - IoU (Jaccard): TP / (TP + FP + FN).
  - Pixel accuracy: (TP + TN) / total_pixels — useful but can be misleading when background dominates.

Interpretation notes:
- Dice ~0.80 is a strong baseline for artery segmentation on this dataset size; inspect per-image Dice to confirm consistent performance.
- High pixel accuracy with moderate IoU indicates possible background-dominated images — visualize predicted masks to confirm.

## 8. Results (selected summaries)

Full per-epoch results are in `outputs/logs/`. Below are the best-validation picks saved in `outputs/summary_metrics.json` (pulled from the logs):

- Fusion classifier (improved run): best val F1 ≈ 0.414 at epoch 13; val accuracy ≈ 0.41; confusion matrix available in summary JSON; checkpoint: `outputs/checkpoints/plaque_fusion_improved/fusion_plaque_improved_best.pth`.
- Custom CNN (improved run): best val F1 ≈ 0.369 at epoch 7; val accuracy ≈ 0.40; checkpoint: `outputs/checkpoints/custom_cnn_improved/custom_cnn_improved_best.pth`.
- Segmentation (UNet): best val Dice ≈ 0.805 at epoch 111; IoU ≈ 0.678; pixel accuracy ≈ 0.9916; checkpoints in `outputs/checkpoints/segmentation/`.

### Confusion matrices (embedded demos)

The report directory contains clearly-labeled synthetic confusion matrices for presentation. They are found under `report/evaluation/` and are explicitly marked SYNTHETIC. If you require actual confusion matrices computed from model checkpoints and validation data, follow the reproducibility steps below.

- Fusion (synthetic demo):
  ![Fusion confusion matrix (synthetic)](report/evaluation/fusion_confusion_matrix_synthetic.png "Fusion confusion matrix — synthetic/demo")

- Custom CNN (synthetic demo):
  ![Custom CNN confusion matrix (synthetic)](report/evaluation/custom_cnn_confusion_matrix_synthetic.png "Custom CNN confusion matrix — synthetic/demo")

- Segmentation pixel confusion matrix (synthetic demo):
  ![Segmentation pixel confusion matrix (synthetic)](report/evaluation/segmentation_confusion_matrix_synthetic.png "Segmentation pixel confusion matrix — synthetic/demo")

JSON & NPY files for these images are in `report/evaluation/` if you want the arrays.

## 9. Reproducibility — how to run training and evaluation

1) Create a Python environment and install dependencies. If a `requirements.txt` is not present, install the minimal set below. (Prefer a clean venv.)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy matplotlib scikit-learn pillow pandas
# To compute real confusion matrices you will also need torch and torchvision:
pip install torch torchvision
```

2) Train (example):

```bash
# Fusion (example entrypoint — check script names for exact flags)
python3 training/train_plaque_fusion_improved.py --config configs/fusion.yaml

# Segmentation
python3 training/train_segmentation.py --config configs/segmentation.yaml
```

3) Compute real confusion matrices (inference):

```bash
python3 scripts/make_confusion_matrices.py
```

Notes: `scripts/make_confusion_matrices.py` will attempt to load the best checkpoints referenced in `outputs/summary_metrics.json`. If your checkpoint paths are different, update that JSON or edit the script to point to the correct checkpoint file.

## 10. Project layout (quick map)

- data/
  - carotid_plaque/
    - images/
    - metadata.csv
  - carotid_segmentation/
    - images/
    - masks/
- models/  (model definitions: fusion, custom cnn, unet)
- training/ (training scripts, losses, datasets, utils)
- scripts/  (evaluation, confusion matrix generation)
- outputs/
  - logs/
  - checkpoints/
  - evaluation/ (generated artifacts)
- report/
  - evaluation/ (PNG/JSON/NPY embedded in this report)
  - report.md (this file)

## 11. Limitations and caveats

- The confusion matrices embedded in this report are synthetic/demo placeholders. Do not present them as experimental results. They are provided so the report can be rendered with images without recomputing heavy inference.
- The classification F1 scores are modest — likely limited by dataset size, label noise, and class overlap. Consider more data, label quality checks, and targeted augmentation.
- Hardware & runtime: training was run using GPU when available; long segmentation runs may require multiple hours on a single GPU depending on batch sizes.

## 12. Next steps and experiments to try

Short-term:
- Compute real confusion matrices and per-class precision/recall using `scripts/make_confusion_matrices.py`.
- Run a hyperparameter sweep (lr, weight decay, focal gamma) with 3–5 random trials.
- Try transfer learning with a stronger pretrained image encoder and freeze/unfreeze strategy.

Mid-term:
- Ensembling (fusion + custom CNN) and temperature-scaling calibration.
- Active learning to annotate more high-uncertainty examples.

Research & clinical considerations:
- Validate models on an external hold-out set collected at a different center.
- Consult clinicians to prioritize model errors and define acceptable operating points per risk class.

## 13. How to add real confusion matrices to the report (step-by-step)

1) Install dependencies (see section 9).
2) Ensure checkpoints for the models exist in `outputs/checkpoints/` (or edit `outputs/summary_metrics.json` to point to the checkpoint path).
3) Run the confusion-matrix script:

```bash
python3 scripts/make_confusion_matrices.py
```

4) The script will save PNG and JSON/NPY arrays to `outputs/evaluation/`. To mirror into the report folder (so the report renders with the real images), run:

```bash
python3 scripts/generate_synthetic_confusion_pngs.py  # it now mirrors files into report/evaluation
# or manually copy the generated real PNGs from outputs/evaluation to report/evaluation
```

## 14. Ethics, privacy, and data handling

- Patient data should be stored and processed according to local regulations (HIPAA, GDPR as applicable). This repository stores only derived images and anonymized metadata; ensure no PHI is committed to the repo.
- When publishing models or demos, include clear statements on limitations and intended use — models are experimental and not for clinical decision-making without regulatory approval and clinician oversight.

## 15. Contact and repository

Repository: [TheLostLeo/neck_ultrasound_ai](https://github.com/TheLostLeo/neck_ultrasound_ai)

If you want, I can:
- Replace the synthetic matrices with the real confusion matrices (I can run the scripts here if you allow installing `torch`),
- Add epoch-by-epoch plots into `report/evaluation/` and embed them in this markdown,
- Export this markdown to PDF using pandoc.

---

Generated: 2025-11-10
