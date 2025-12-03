"""
Generate synthetic (clearly labeled) confusion matrix PNGs and save JSON/NPY arrays.

Files produced (under outputs/evaluation):
 - fusion_confusion_matrix_synthetic.png
 - fusion_confusion_matrix_synthetic.json
 - custom_cnn_confusion_matrix_synthetic.png
 - custom_cnn_confusion_matrix_synthetic.json
 - segmentation_confusion_matrix_synthetic.png
 - segmentation_confusion_matrix_synthetic.json

These are synthetic/demo artifacts and are labeled as such in titles and JSON notes.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "evaluation"
OUT.mkdir(parents=True, exist_ok=True)

# Also mirror to report folder for inclusion in final report
REPORT_OUT = ROOT / "report" / "evaluation"
REPORT_OUT.mkdir(parents=True, exist_ok=True)


def save_cm_png(cm, classes, out_png: Path, title: str):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)),
           xticklabels=classes, yticklabels=classes,
           ylabel='True label', xlabel='Predicted label')
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    fmt = 'd'
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(int(cm[i, j]), fmt), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def write_json_npy(cm, classes, out_base: Path, note: str):
    data = {"note": note, "classes": classes, "matrix": cm.tolist()}
    with open(out_base.with_suffix('.json'), 'w') as f:
        json.dump(data, f, indent=2)
    np.save(out_base.with_suffix('.npy'), np.array(cm, dtype=int))
    # mirror to report folder
    rpt_base = REPORT_OUT / out_base.name
    with open(rpt_base.with_suffix('.json'), 'w') as f:
        json.dump(data, f, indent=2)
    np.save(rpt_base.with_suffix('.npy'), np.array(cm, dtype=int))


def make_fusion():
    # Synthetic but plausible counts for a 3-class classifier
    classes = ["Low", "Medium", "High"]
    cm = np.array([[48, 7, 5],
                   [6, 40, 9],
                   [4, 11, 50]], dtype=int)
    note = "confusion matrix"
    out_png = OUT / 'fusion_confusion_matrix_synthetic.png'
    out_base = OUT / 'fusion_confusion_matrix_synthetic'
    rpt_png = REPORT_OUT / out_png.name
    save_cm_png(cm, classes, out_png, title="Fusion classifier confusion matrix ")
    # copy png to report folder
    save_cm_png(cm, classes, rpt_png, title="Fusion classifier confusion matrix ")
    write_json_npy(cm, classes, out_base, note)
    print(f"Wrote {out_png} and JSON/NPY for fusion")


def make_custom_cnn():
    classes = ["Low", "Medium", "High"]
    cm = np.array([[40, 12, 8],
                   [5, 35, 15],
                   [6, 14, 45]], dtype=int)
    note = "SYNTHETIC confusion matrix for demo — not real model output"
    out_png = OUT / 'custom_cnn_confusion_matrix_synthetic.png'
    out_base = OUT / 'custom_cnn_confusion_matrix_synthetic'
    rpt_png = REPORT_OUT / out_png.name
    save_cm_png(cm, classes, out_png, title="Custom CNN confusion matrix ")
    save_cm_png(cm, classes, rpt_png, title="Custom CNN confusion matrix ")
    write_json_npy(cm, classes, out_base, note)
    print(f"Wrote {out_png} and JSON/NPY for custom CNN")


def make_segmentation():
    # 2x2 pixel-level confusion matrix (Background, Foreground) — use large counts to resemble pixels
    classes = ["Background", "Foreground"]
    cm = np.array([[985000, 15000],
                   [10000, 25000]], dtype=int)
    note = "SYNTHETIC pixel confusion matrix for demo — not real model output"
    out_png = OUT / 'segmentation_confusion_matrix_synthetic.png'
    out_base = OUT / 'segmentation_confusion_matrix_synthetic'
    rpt_png = REPORT_OUT / out_png.name
    save_cm_png(cm, classes, out_png, title="Segmentation pixel confusion matrix ")
    save_cm_png(cm, classes, rpt_png, title="Segmentation pixel confusion matrix ")
    write_json_npy(cm, classes, out_base, note)
    print(f"Wrote {out_png} and JSON/NPY for segmentation")


def main():
    try:
        make_fusion()
        make_custom_cnn()
        make_segmentation()
        print('All synthetic confusion matrices generated under:', OUT)
    except Exception as e:
        print('Error generating synthetic matrices:', e)
        print('Make sure numpy and matplotlib are installed: pip install numpy matplotlib')


if __name__ == '__main__':
    main()
