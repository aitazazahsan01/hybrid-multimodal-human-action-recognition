"""
End-to-End Multimodal Hybrid HAR Network Architecture.
Combines Video Spatial Stream, Sensor Temporal Stream, and Transformer Fusion.
"""

import torch
import torch.nn as nn
from .video_stream import VideoSpatialStream
from .sensor_stream import SensorTemporalStream
from .fusion import TransformerCrossAttentionFusion


class MultimodalHybridHAR(nn.Module):
    """
    Complete Hybrid HAR PyTorch Architecture.
    """
    def __init__(self, num_classes=6, d_model=256, num_frames=16):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.num_frames = num_frames

        self.video_stream = VideoSpatialStream(d_model=d_model)
        self.sensor_stream = SensorTemporalStream(d_model=d_model)
        self.fusion = TransformerCrossAttentionFusion(d_model=d_model)

        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, video, sensor):
        # video: (B, F, C, H, W), sensor: (B, 3, L)
        v_feat = self.video_stream(video)   # (B, F, d_model)
        s_feat = self.sensor_stream(sensor) # (B, 1, d_model)

        fused_feat = self.fusion(v_feat, s_feat) # (B, d_model)
        logits = self.classifier(fused_feat)     # (B, num_classes)
        return logits
