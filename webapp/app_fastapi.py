"""FastAPI backend for neck ultrasound AI inference.

This provides REST API endpoints for:
- Segmentation (U-Net)
- Plaque classification (Fusion model with clinical data)
- Plaque classification (Custom CNN, image-only)
- Combined inference (all models)
"""
import sys
from pathlib import Path
from typing import Optional, List
import io
import base64
from datetime import datetime

import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.inference_pipeline import UnifiedInferencePipeline

# Initialize FastAPI app
app = FastAPI(
    title="Neck Ultrasound AI API",
    description="AI-powered carotid ultrasound analysis with segmentation and plaque risk assessment",
    version="1.0.0",
)

# Add CORS middleware for web access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global inference pipeline (loaded on startup)
inference_pipeline: Optional[UnifiedInferencePipeline] = None


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    success: bool
    timestamp: str
    segmentation: Optional[dict] = None
    fusion_classification: Optional[dict] = None
    custom_cnn_classification: Optional[dict] = None
    error: Optional[str] = None


@app.on_event("startup")
async def load_models():
    """Load all models on server startup."""
    global inference_pipeline
    
    try:
        print("\n" + "="*70)
        print("Loading models...")
        print("="*70)
        
        seg_checkpoint = "outputs/checkpoints/segmentation/unet_segmentation_best.pth"
        fusion_checkpoint = "outputs/checkpoints/plaque_fusion/fusion_plaque_best.pth"
        cnn_checkpoint = "outputs/checkpoints/custom_cnn/custom_cnn_best.pth"
        
        inference_pipeline = UnifiedInferencePipeline(
            seg_checkpoint,
            fusion_checkpoint,
            cnn_checkpoint
        )
        
        print("="*70)
        print("✓ All models loaded successfully!")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Server will start but predictions will fail.")
        inference_pipeline = None


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "ok",
        "service": "Neck Ultrasound AI",
        "version": "1.0.0",
        "models_loaded": inference_pipeline is not None,
        "endpoints": [
            "/predict - Complete analysis (all models)",
            "/predict/segmentation - Segmentation only",
            "/predict/classification - Classification only",
            "/health - Model status"
        ]
    }


@app.get("/health")
async def health_check():
    """Check if models are loaded and ready."""
    if inference_pipeline is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "models_loaded": False,
                "message": "Models not loaded. Check server logs."
            }
        )
    
    return {
        "status": "healthy",
        "models_loaded": True,
        "models": {
            "segmentation": "UNet (Dice=0.75, IoU=0.61)",
            "fusion_classification": "Fusion Model (F1=0.40, Acc=48%)",
            "custom_cnn": "Custom CNN (F1=0.37, Acc=40%)"
        }
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_complete(
    file: UploadFile = File(..., description="Ultrasound image file"),
    age: Optional[float] = Form(None, description="Patient age (years)"),
    blood_pressure: Optional[float] = Form(None, description="Systolic BP (mmHg)"),
    cholesterol: Optional[float] = Form(None, description="Total cholesterol (mg/dL)"),
    bmi: Optional[float] = Form(None, description="Body Mass Index"),
):
    """
    Run complete inference pipeline (segmentation + classification).
    
    - **file**: Ultrasound image (PNG, JPG, etc.)
    - **age**: Patient age (optional, default=60)
    - **blood_pressure**: Systolic BP (optional, default=120)
    - **cholesterol**: Total cholesterol (optional, default=200)
    - **bmi**: Body Mass Index (optional, default=25)
    """
    if inference_pipeline is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Read uploaded file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Save temporary file
        temp_path = f"/tmp/ultrasound_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(temp_path, image)
        
        # Prepare clinical features
        clinical = None
        if age is not None or blood_pressure is not None or cholesterol is not None or bmi is not None:
            clinical = np.array([
                age or 60.0,
                blood_pressure or 120.0,
                cholesterol or 200.0,
                bmi or 25.0
            ])
        
        # Run inference
        results = inference_pipeline.predict(temp_path, clinical)
        
        # Clean up temp file
        Path(temp_path).unlink(missing_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        if 'mask' in results['segmentation']:
            del results['segmentation']['mask']  # Remove large array
        if 'mask_overlay' in results['segmentation']:
            del results['segmentation']['mask_overlay']  # Remove large array
        
        return PredictionResponse(
            success=True,
            timestamp=datetime.now().isoformat(),
            segmentation=results['segmentation'],
            fusion_classification=results['fusion_classification'],
            custom_cnn_classification=results['custom_cnn_classification']
        )
        
    except Exception as e:
        return PredictionResponse(
            success=False,
            timestamp=datetime.now().isoformat(),
            error=str(e)
        )


@app.post("/predict/segmentation")
async def predict_segmentation(
    file: UploadFile = File(..., description="Ultrasound image file"),
):
    """
    Run segmentation only (U-Net model).
    
    Returns carotid artery segmentation mask and metrics.
    """
    if inference_pipeline is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Read uploaded file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Save temporary file
        temp_path = f"/tmp/ultrasound_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(temp_path, image)
        
        # Run segmentation
        results = inference_pipeline.segmentation.predict(temp_path)
        
        # Clean up
        Path(temp_path).unlink(missing_ok=True)
        
        # Remove large arrays
        if 'mask' in results:
            del results['mask']
        if 'mask_overlay' in results:
            del results['mask_overlay']
        
        return {
            "success": True,
            "timestamp": datetime.now().isoformat(),
            "results": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/classification")
async def predict_classification(
    file: UploadFile = File(..., description="Ultrasound image file"),
    age: Optional[float] = Form(60.0, description="Patient age"),
    blood_pressure: Optional[float] = Form(120.0, description="Systolic BP"),
    cholesterol: Optional[float] = Form(200.0, description="Cholesterol"),
    bmi: Optional[float] = Form(25.0, description="BMI"),
    use_fusion: bool = Form(True, description="Use fusion model (vs custom CNN)")
):
    """
    Run plaque classification only.
    
    - **use_fusion=true**: Use Fusion model (image + clinical data)
    - **use_fusion=false**: Use Custom CNN (image only)
    """
    if inference_pipeline is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Read uploaded file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Save temporary file
        temp_path = f"/tmp/ultrasound_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(temp_path, image)
        
        # Run classification
        if use_fusion:
            clinical = np.array([age, blood_pressure, cholesterol, bmi])
            results = inference_pipeline.fusion.predict(temp_path, clinical)
            model_used = "Fusion Model"
        else:
            results = inference_pipeline.custom_cnn.predict(temp_path)
            model_used = "Custom CNN"
        
        # Clean up
        Path(temp_path).unlink(missing_ok=True)
        
        return {
            "success": True,
            "timestamp": datetime.now().isoformat(),
            "model": model_used,
            "results": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
