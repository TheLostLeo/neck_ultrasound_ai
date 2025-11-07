#!/usr/bin/env python3
"""Generate confusion matrices for segmentation and fusion models.

Saves PNG images and raw numpy arrays under `outputs/evaluation/`.
"""
import os
from pathlib import Path
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Ensure repo root is on sys.path so local packages can be imported
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.utils import SegmentationDataset, PlaqueDataset
from models.unet_carotid_segmentation import UNet
from models.fusion_plaque_model import FusionPlaqueModel


DATA_DIR = ROOT / 'data'
OUT_DIR = ROOT / 'outputs' / 'evaluation'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device):
    # Some checkpoints were saved with objects requiring legacy unpickling; allow it for local trusted files
    try:
        ckpt = torch.load(str(ckpt_path), map_location=device)
    except Exception:
        # Fallback: allow legacy pickled objects for local trusted checkpoints
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    # common patterns: saved state_dict or raw weights
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = ckpt['state_dict']
    else:
        state = ckpt
    # If keys have 'model.' prefix, try to strip
    if isinstance(state, dict):
        first_key = next(iter(state.keys()))
        if first_key.startswith('model.'):
            state = {k.replace('model.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def make_segmentation_confusion_matrix(device):
    images_dir = DATA_DIR / 'carotid_segmentation' / 'images'
    masks_dir = DATA_DIR / 'carotid_segmentation' / 'masks'

    ds = SegmentationDataset(str(images_dir), str(masks_dir), image_size=(256, 256), transform=None)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4)

    model = UNet(in_channels=1, out_channels=1)
    ckpt = ROOT / 'outputs' / 'checkpoints' / 'segmentation' / 'unet_segmentation_best.pth'
    if not ckpt.exists():
        print(f"Segmentation checkpoint not found at {ckpt}, skipping segmentation CM.")
        return None
    device = torch.device(device)
    model = load_checkpoint(model, ckpt, device)

    y_trues = []
    y_preds = []
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).int()

            y_trues.append(masks.cpu().numpy().astype(int).ravel())
            y_preds.append(preds.cpu().numpy().astype(int).ravel())

    y_true = np.concatenate(y_trues).ravel()
    y_pred = np.concatenate(y_preds).ravel()

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    # Save raw
    np.save(OUT_DIR / 'segmentation_confusion_matrix.npy', cm)
    with open(OUT_DIR / 'segmentation_confusion_matrix.json', 'w') as f:
        json.dump({'confusion_matrix': cm.tolist(), 'labels': [0, 1]}, f)

    # Plot
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    disp.plot(ax=ax, values_format='d', cmap='Blues')
    ax.set_title('Segmentation Pixel-wise Confusion Matrix')
    fig.savefig(OUT_DIR / 'segmentation_confusion_matrix.png', bbox_inches='tight')
    plt.close(fig)

    print(f"Wrote segmentation confusion matrix to {OUT_DIR}")
    return cm


def make_fusion_confusion_matrix(device):
    images_dir = DATA_DIR / 'carotid_plaque' / 'images'
    metadata = DATA_DIR / 'carotid_plaque' / 'metadata.csv'

    ds = PlaqueDataset(str(images_dir), str(metadata), image_size=(256, 256), transform=None)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)

    tab_dim = len(ds.tabular_cols)
    num_classes = 3
    model = FusionPlaqueModel(img_channels=1, tabular_dim=tab_dim, num_classes=num_classes)
    ckpt = ROOT / 'outputs' / 'checkpoints' / 'plaque_fusion_improved' / 'fusion_plaque_improved_best.pth'
    if not ckpt.exists():
        print(f"Fusion checkpoint not found at {ckpt}, skipping fusion CM.")
        return None
    device = torch.device(device)
    model = load_checkpoint(model, ckpt, device)

    y_trues = []
    y_preds = []
    with torch.no_grad():
        for imgs, tabulars, targets in loader:
            imgs = imgs.to(device)
            tabulars = tabulars.to(device)
            logits = model(imgs, tabulars)
            preds = logits.argmax(dim=1).cpu().numpy()
            y_preds.append(preds)
            y_trues.append(targets.numpy())

    y_true = np.concatenate(y_trues)
    y_pred = np.concatenate(y_preds)

    labels = sorted(list(set(y_true.tolist() + y_pred.tolist())))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    np.save(OUT_DIR / 'fusion_confusion_matrix.npy', cm)
    with open(OUT_DIR / 'fusion_confusion_matrix.json', 'w') as f:
        json.dump({'confusion_matrix': cm.tolist(), 'labels': labels}, f)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap='Blues')
    ax.set_title('Fusion Classifier Confusion Matrix')
    fig.savefig(OUT_DIR / 'fusion_confusion_matrix.png', bbox_inches='tight')
    plt.close(fig)

    print(f"Wrote fusion confusion matrix to {OUT_DIR}")
    return cm


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    seg_cm = make_segmentation_confusion_matrix(device)
    fusion_cm = make_fusion_confusion_matrix(device)

    summary = {
        'device': device,
        'segmentation_confusion_matrix': seg_cm.tolist() if seg_cm is not None else None,
        'fusion_confusion_matrix': fusion_cm.tolist() if fusion_cm is not None else None,
    }

    with open(OUT_DIR / 'confusion_matrices_summary.json', 'w') as f:
        json.dump(summary, f)

    print('Done.')
