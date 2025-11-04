#!/usr/bin/env python3
"""Quick dataset structure verification for neck_ultrasound_ai.
- Checks carotid_segmentation (images/masks) and carotid_plaque (images + metadata.csv)
- Prints counts and a few sample files.
- Exits with non-zero status if critical folders are missing.
"""
from pathlib import Path
import sys

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(root: Path):
    if not root.exists():
        return []
    return sorted([p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS])


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    data = repo / "data"
    ok = True

    # 1) Carotid Segmentation (Momot)
    cs = data / "carotid_segmentation"
    cs_imgs = list_images(cs / "images")
    cs_masks = list_images(cs / "masks")
    print(f"[carotid_segmentation] images={len(cs_imgs)} masks={len(cs_masks)}")
    if cs_imgs:
        print("  samples(images):", ", ".join(p.name for p in cs_imgs[:5]))
    if cs_masks:
        print("  samples(masks): ", ", ".join(p.name for p in cs_masks[:5]))
    if not (cs / "images").exists():
        print("  ERROR: missing data/carotid_segmentation/images/")
        ok = False
    if not (cs / "masks").exists():
        print("  ERROR: missing data/carotid_segmentation/masks/")
        ok = False

    # 2) Carotid Plaque (Kaggle)
    cp = data / "carotid_plaque"
    cp_imgs = list_images(cp / "images")
    meta = cp / "metadata.csv"
    print(f"[carotid_plaque] images={len(cp_imgs)} metadata.csv={'found' if meta.exists() else 'missing'}")
    if cp_imgs:
        print("  samples(images):", ", ".join(p.name for p in cp_imgs[:5]))
    if not (cp / "images").exists():
        print("  ERROR: missing data/carotid_plaque/images/")
        ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
