"""Unified inference pipeline stub.
"""
from pathlib import Path
from typing import Any


def run_inference(image_path: str, model: Any, config: dict) -> dict:
    """Run inference on a single image and return result dict (stub)."""
    return {"mask": None, "score": 0.0}
