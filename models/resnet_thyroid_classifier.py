"""ResNet-18 based classifier stub for thyroid classification.
"""
from typing import Optional
import torch
import torch.nn as nn
from torchvision import models


class ResNetThyroidClassifier(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = False):
        super().__init__()
        self.backbone = models.resnet18(pretrained=pretrained)
        # adapt for grayscale
        if self.backbone.conv1.in_channels != 3:
            self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
