"""
Unit Tests for Data Transforms and Data Loader Modules.
"""

import torch
import numpy as np
from src.data.transforms import SensorTransforms


def test_sensor_transforms():
    transform = SensorTransforms(target_len=99, channels=3)
    features = np.random.randn(100).astype(np.float32)
    tensor = transform(features)
    assert tensor.shape == (3, 33), f"Expected shape (3, 33), got {tensor.shape}"
    assert tensor.dtype == torch.float32, "Expected float32 tensor"
