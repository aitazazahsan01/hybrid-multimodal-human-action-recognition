"""
Unit Tests for Model Architecture Forward Passes.
"""

import torch
from src.models.video_stream import VideoSpatialStream
from src.models.sensor_stream import SensorTemporalStream
from src.models.fusion import TransformerCrossAttentionFusion
from src.models.hybrid_har import MultimodalHybridHAR


def test_sensor_stream_forward():
    stream = SensorTemporalStream(in_channels=3, out_channels=64, d_model=256)
    x = torch.randn(2, 3, 33)
    out = stream(x)
    assert out.shape == (2, 1, 256), f"Expected shape (2, 1, 256), got {out.shape}"


def test_fusion_forward():
    fusion = TransformerCrossAttentionFusion(d_model=256, nhead=8, dim_feedforward=512, num_layers=2)
    video_seq = torch.randn(2, 16, 256)
    sensor_seq = torch.randn(2, 1, 256)
    out = fusion(video_seq, sensor_seq)
    assert out.shape == (2, 256), f"Expected shape (2, 256), got {out.shape}"
