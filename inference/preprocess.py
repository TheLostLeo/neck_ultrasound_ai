"""Image preprocessing utilities for inference."""
from typing import Tuple, Optional
import numpy as np
import cv2
import torch


def preprocess_ultrasound_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (256, 256),
    normalize: bool = True,
    to_tensor: bool = True
) -> np.ndarray | torch.Tensor:
    """
    Preprocess ultrasound image for model inference.
    
    This function performs the same preprocessing steps used during training:
    1. Convert to grayscale (if needed)
    2. Resize to target size
    3. Normalize pixel values to [0, 1]
    4. Optionally convert to PyTorch tensor with batch dimension
    
    Args:
        image: Input image as numpy array (H, W) or (H, W, C)
        target_size: Target size (height, width) for resizing
        normalize: Whether to normalize pixel values to [0, 1]
        to_tensor: Whether to convert to PyTorch tensor with shape [1, 1, H, W]
    
    Returns:
        Preprocessed image as numpy array or PyTorch tensor
        
    Example:
        >>> img = cv2.imread('ultrasound.png')
        >>> processed = preprocess_ultrasound_image(img)
        >>> # Ready to feed to model: model(processed)
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    
    # Resize to target size
    if image.shape[:2] != target_size:
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    
    # Convert to float32
    image = image.astype(np.float32)
    
    # Normalize to [0, 1]
    if normalize:
        if image.max() > 1.0:
            image = image / 255.0
    
    # Convert to tensor if requested
    if to_tensor:
        image = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    
    return image


def preprocess_for_segmentation(
    image: np.ndarray,
    image_size: int = 256
) -> torch.Tensor:
    """
    Preprocess image specifically for segmentation model (U-Net).
    
    Args:
        image: Input ultrasound image (can be color or grayscale)
        image_size: Target size (will be square: image_size x image_size)
    
    Returns:
        Tensor ready for U-Net model with shape [1, 1, image_size, image_size]
    """
    return preprocess_ultrasound_image(
        image,
        target_size=(image_size, image_size),
        normalize=True,
        to_tensor=True
    )


def preprocess_for_classification(
    image: np.ndarray,
    tabular_features: Optional[np.ndarray] = None,
    image_size: int = 256,
    tabular_mean: Optional[np.ndarray] = None,
    tabular_std: Optional[np.ndarray] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Preprocess image and tabular features for plaque classification models.
    
    Args:
        image: Input ultrasound image
        tabular_features: Optional clinical features (age, BP, cholesterol, BMI)
        image_size: Target image size
        tabular_mean: Mean values for normalizing tabular features
        tabular_std: Std values for normalizing tabular features
    
    Returns:
        Tuple of (image_tensor, tabular_tensor)
        - image_tensor: [1, 1, image_size, image_size]
        - tabular_tensor: [1, num_features] or None if no tabular features
        
    Example:
        >>> img = cv2.imread('plaque.png')
        >>> clinical = np.array([65, 140, 220, 28.5])  # age, BP, chol, BMI
        >>> img_tensor, tab_tensor = preprocess_for_classification(img, clinical)
        >>> # For Fusion model: output = model(img_tensor, tab_tensor)
        >>> # For Custom CNN: output = model(img_tensor)
    """
    # Preprocess image
    image_tensor = preprocess_ultrasound_image(
        image,
        target_size=(image_size, image_size),
        normalize=True,
        to_tensor=True
    )
    
    # Preprocess tabular features if provided
    tabular_tensor = None
    if tabular_features is not None:
        tabular_features = np.array(tabular_features, dtype=np.float32)
        
        # Normalize if mean and std are provided
        if tabular_mean is not None and tabular_std is not None:
            tabular_mean = np.array(tabular_mean, dtype=np.float32)
            tabular_std = np.array(tabular_std, dtype=np.float32)
            tabular_features = (tabular_features - tabular_mean) / tabular_std
        
        # Convert to tensor with batch dimension
        tabular_tensor = torch.from_numpy(tabular_features).unsqueeze(0).float()
    
    return image_tensor, tabular_tensor


def load_image(image_path: str) -> np.ndarray:
    """
    Load image from file path.
    
    Args:
        image_path: Path to image file
    
    Returns:
        Image as numpy array
    
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image can't be loaded
    """
    image = cv2.imread(image_path)
    
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    return image
