"""Generate confusion matrices for the Fusion classifier and U-Net segmentation.

Writes PNG visualizations and raw numpy arrays to outputs/evaluation/

Usage: run from repository root: python scripts/make_confusion_matrices.py
"""
import json
import os
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

# We try to import project dataset and model utilities; fall back to simple loaders if imports fail.
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

OUTPUT_DIR = ROOT / "outputs" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_cm_png(cm, classes, out_path, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)),
           xticklabels=classes, yticklabels=classes,
           ylabel='True label', xlabel='Predicted label', title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(int(cm[i, j]), fmt), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_classification_cm():
    """Load validation labels/predictions for Fusion classifier.
    We'll try to reuse an existing log confusion matrix from outputs/summary_metrics.json if available.
    Otherwise this script will attempt to run a quick inference using the provided checkpoint paths —
    but because model code paths may vary, we first prefer to read stored confusion matrices from logs.
    """
    summary = ROOT / "outputs" / "summary_metrics.json"
    if summary.exists():
        with open(summary) as f:
            data = json.load(f)
        fusion = data.get('models', {}).get('fusion', {})
        cm = fusion.get('best_validation', {}).get('confusion_matrix')
        if cm is not None:
            cm = np.array(cm, dtype=int)
            save_cm_png(cm, classes=['Low','Medium','High'],
                        out_path=OUTPUT_DIR / 'fusion_confusion_matrix.png',
                        title='Fusion classifier confusion matrix (validation)')
            np.save(OUTPUT_DIR / 'fusion_confusion_matrix.npy', cm)
            with open(OUTPUT_DIR / 'fusion_confusion_matrix.json', 'w') as f:
                json.dump(cm.tolist(), f)
            print('Saved fusion confusion matrix from summary_metrics.json')
            return

    # Fallback: attempt to run inference — minimal implementation (may require project imports)
    print('No stored fusion confusion matrix found; inference fallback not implemented in this environment.')


def compute_segmentation_cm():
    """Compute pixel-wise confusion matrix for segmentation from logs if available.
    We prefer to compute it from validation set predictions, but if not present, we'll read summary metrics.
    """
    summary = ROOT / "outputs" / "summary_metrics.json"
    if summary.exists():
        with open(summary) as f:
            data = json.load(f)
        seg = data.get('models', {}).get('segmentation_unet', {})
        best = seg.get('best_validation', {})
        # no pixel confusion matrix stored in summary — we can't reconstruct it from Dice/IoU alone.
    # We'll try to create a simple 2x2 (background/foreground) placeholder based on dice if available
    dice = best.get('dice') if best else None
    if dice:
        # This is only an illustrative placeholder (not an actual confusion matrix)
        # Use dice = 2*TP/(2*TP + FP + FN) -> can't uniquely determine TP/FP/FN without counts.
        # We'll save a placeholder and note it in a JSON file.
        placeholder = np.array([[0, 0], [0, 0]], dtype=int)
        save_cm_png(placeholder, classes=['Background','Foreground'],
                    out_path=OUTPUT_DIR / 'segmentation_confusion_matrix_placeholder.png',
                    title='Segmentation confusion matrix (placeholder)')
        np.save(OUTPUT_DIR / 'segmentation_confusion_matrix_placeholder.npy', placeholder)
        with open(OUTPUT_DIR / 'segmentation_confusion_matrix_placeholder.json', 'w') as f:
            json.dump({'note': 'placeholder — compute with real predictions', 'dice': dice}, f)
        print('Saved segmentation placeholder confusion matrix (no pixel-wise data available).')
        return

    print('No segmentation confusion matrix could be created automatically in this environment.')


def main():
    compute_classification_cm()
    compute_segmentation_cm()


if __name__ == '__main__':
    main()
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
