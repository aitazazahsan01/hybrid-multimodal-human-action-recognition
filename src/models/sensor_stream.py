"""
Sensor Temporal Feature Extractor using 1D CNN.
"""

import torch
import torch.nn as nn


class SensorTemporalStream(nn.Module):
    """
    Extracts temporal embeddings from 3-channel (X, Y, Z) sensor signals using 1D ConvNet.
    """
    def __init__(self, in_channels=3, out_channels=64, d_model=256):
        super().__init__()
        self.conv_net = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=out_channels, out_channels=d_model, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(1)
        )

    def forward(self, x):
        # Input shape: (B, C, L) e.g., (B, 3, 33)
        feats = self.conv_net(x)        # (B, d_model, 1)
        out = feats.transpose(1, 2)     # (B, 1, d_model)
        return out
