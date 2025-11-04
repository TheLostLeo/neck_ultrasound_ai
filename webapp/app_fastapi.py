"""Minimal FastAPI app for model inference endpoints."""
from fastapi import FastAPI, UploadFile, File

app = FastAPI(title="neck_ultrasound_ai API")


@app.get("/")
async def root():
    return {"status": "ok", "service": "neck_ultrasound_ai"}


@app.post("/infer/image")
async def infer_image(file: UploadFile = File(...)):
    # placeholder: accept file and return a stub response
    return {"filename": file.filename, "result": "stub"}
