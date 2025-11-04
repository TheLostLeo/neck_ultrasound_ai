"""Compare multimodal pipeline vs Custom CNN (stub)."""
from typing import Dict, Any


def compare_models(image_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
    # In a full implementation, call run_inference() and run_custom_cnn() and aggregate results
    return {
        "input": image_path,
        "multimodal": {"plaque_class": "Unknown", "confidence": 0.0},
        "custom_cnn": {"pred_class": "Unknown", "confidence": 0.0},
    }
