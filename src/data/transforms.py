"""
Data Transformation and Normalization Utilities for Video Frames and Sensor Signals.
"""

import cv2
import numpy as np
import torch


class VideoTransforms:
    """
    Video frame resizing, RGB conversion, frame sampling, and normalization transform.
    """
    def __init__(self, num_frames=16, img_size=112):
        self.num_frames = num_frames
        self.img_size = img_size

    def __call__(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count == 0:
            frame_count = self.num_frames

        indices = np.linspace(0, frame_count - 1, self.num_frames, dtype=int)
        frames = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            else:
                frame = cv2.resize(frame, (self.img_size, self.img_size))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()

        # (F, H, W, C) -> (F, C, H, W) normalized to [0, 1]
        tensor = torch.tensor(np.array(frames), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        return tensor


class SensorTransforms:
    """
    1D Sensor signal windowing, padding, and channel transposition transform.
    """
    def __init__(self, target_len=99, channels=3):
        self.target_len = target_len
        self.channels = channels

    def __call__(self, features):
        padded = np.pad(features, (0, max(0, 100 - len(features))), 'constant')
        reshaped = padded[:self.target_len].reshape(self.channels, self.target_len // self.channels)
        return torch.tensor(reshaped, dtype=torch.float32)
