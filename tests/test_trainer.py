"""
Unit Tests for Trainer Initialization and Config.
"""

from src.models.hybrid_har import MultimodalHybridHAR


def test_hybrid_har_instantiation():
    model = MultimodalHybridHAR(num_classes=6, d_model=256, num_frames=16)
    assert model.num_classes == 6
    assert model.d_model == 256
    assert model.num_frames == 16
