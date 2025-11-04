"""Fusion model for plaque risk prediction: CNN (images) + MLP (tabular features).

Combines image features from a CNN encoder with clinical/tabular features
for multimodal risk assessment.
"""
from typing import Optional
import torch
import torch.nn as nn


class ImageEncoder(nn.Module):
    """CNN encoder for ultrasound images."""
    
    def __init__(self, in_channels: int = 1, feature_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            # Conv block 1
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Conv block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Conv block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Conv block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.fc(x)
        return x


class TabularEncoder(nn.Module):
    """MLP encoder for tabular/clinical features."""
    
    def __init__(self, input_dim: int = 10, feature_dim: int = 128, hidden_dims: Optional[list] = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 128]
        
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, feature_dim))
        layers.append(nn.ReLU(inplace=True))
        
        self.encoder = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class FusionPlaqueModel(nn.Module):
    """
    Multimodal fusion model for plaque risk prediction.
    
    Combines image features from ultrasound with clinical/tabular features
    for risk classification (e.g., Low/Moderate/High risk).
    
    Args:
        img_channels: Number of image channels (1 for grayscale)
        tabular_dim: Number of tabular features
        num_classes: Number of risk classes (3 for Low/Moderate/High)
        img_feature_dim: Dimension of image feature vector
        tab_feature_dim: Dimension of tabular feature vector
        fusion_hidden: Hidden dimension in fusion head
    """
    
    def __init__(
        self, 
        img_channels: int = 1,
        tabular_dim: int = 10,
        num_classes: int = 3,
        img_feature_dim: int = 128,
        tab_feature_dim: int = 128,
        fusion_hidden: int = 128,
    ):
        super().__init__()
        
        self.img_encoder = ImageEncoder(img_channels, img_feature_dim)
        self.tab_encoder = TabularEncoder(tabular_dim, tab_feature_dim)
        
        # Fusion head
        fusion_input_dim = img_feature_dim + tab_feature_dim
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden),
            nn.BatchNorm1d(fusion_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(fusion_hidden, fusion_hidden // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(fusion_hidden // 2, num_classes),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, img: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: Image tensor [batch, channels, height, width]
            tabular: Tabular features [batch, num_features]
        
        Returns:
            Logits [batch, num_classes]
        """
        img_features = self.img_encoder(img)
        tab_features = self.tab_encoder(tabular)
        
        # Concatenate features
        fused = torch.cat([img_features, tab_features], dim=1)
        logits = self.fusion_head(fused)
        
        return logits


if __name__ == "__main__":
    # Test model
    model = FusionPlaqueModel(
        img_channels=1,
        tabular_dim=10,
        num_classes=3,
    )
    
    batch_size = 4
    img = torch.randn(batch_size, 1, 256, 256)
    tabular = torch.randn(batch_size, 10)
    
    logits = model(img, tabular)
    print(f"Image input shape: {img.shape}")
    print(f"Tabular input shape: {tabular.shape}")
    print(f"Output logits shape: {logits.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test with softmax
    probs = torch.softmax(logits, dim=1)
    print(f"Probabilities shape: {probs.shape}")
    print(f"Sample probabilities: {probs[0]}")
