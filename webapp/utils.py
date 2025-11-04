"""Webapp utility helpers (stubs)."""

def allowed_file(filename: str) -> bool:
    return filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
