"""Inference for Custom CNN (stub)."""
from typing import Dict, Any
from pathlib import Path


def run_custom_cnn(image_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
    # Placeholder: load image, preprocess, run model, postprocess
    p = Path(image_path)
    return {
        "model": "Custom CNN",
        "input": str(p.name),
        "pred_class": "Unknown",
        "confidence": 0.0,
        "gradcam": None,
    }
