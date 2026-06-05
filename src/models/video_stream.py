"""
Video Spatial Feature Extractor using MobileNetV2 2D CNN backbone.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class VideoSpatialStream(nn.Module):
    """
    Extracts spatial embeddings for each video frame using MobileNetV2 features.
    """
    def __init__(self, d_model=256, freeze_until="features.18"):
        super().__init__()
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
        mobilenet = models.mobilenet_v2(weights=weights)
        self.backbone = nn.Sequential(*list(mobilenet.children())[:-1])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze early layers
        for name, param in self.backbone.named_parameters():
            if freeze_until not in name:
                param.requires_grad = False

        self.projection = nn.Linear(1280, d_model)

    def forward(self, x):
        # Input shape: (B, F, C, H, W)
        B, F, C, H, W = x.shape
        x_reshaped = x.view(B * F, C, H, W)
        feats = self.backbone(x_reshaped)
        feats = self.pool(feats)
        feats = feats.view(B, F, -1)
        out = self.projection(feats)
        return out  # Output shape: (B, F, d_model)
