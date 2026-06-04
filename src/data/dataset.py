"""
Dual Multimodal PyTorch Dataset Implementation.
Synchronizes visual action clips from UCF50 with smartphone sensor data from WISDM.
"""

import glob
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .transforms import VideoTransforms, SensorTransforms


class DualMultimodalDataset(Dataset):
    """
    PyTorch Dataset pairing video frames with sensor features across aligned action categories.
    """
    DEFAULT_CLASS_MAP = {
        0: {'video_folder': 'WalkingWithDog', 'sensor_label': 'WALKING', 'name': 'Walking'},
        1: {'video_folder': 'JumpingJack',    'sensor_label': 'WALKING_UPSTAIRS', 'name': 'Jumping'},
        2: {'video_folder': 'TaiChi',         'sensor_label': 'STANDING', 'name': 'Standing'},
        3: {'video_folder': 'PlayingGuitar',  'sensor_label': 'SITTING', 'name': 'Sitting/Hand-Movement'},
        4: {'video_folder': 'BenchPress',     'sensor_label': 'LAYING', 'name': 'Laying/Pushing'},
        5: {'video_folder': 'Skiing',         'sensor_label': 'WALKING_DOWNSTAIRS', 'name': 'Downward/Sliding'}
    }

    def __init__(self, video_dir, sensor_csv_path, num_frames=16, img_size=112, class_map=None):
        self.num_frames = num_frames
        self.img_size = img_size
        self.class_map = class_map or self.DEFAULT_CLASS_MAP

        self.video_transform = VideoTransforms(num_frames=num_frames, img_size=img_size)
        self.sensor_transform = SensorTransforms()

        if os.path.exists(sensor_csv_path):
            self.sensor_df = pd.read_csv(sensor_csv_path)
            self.sensor_labels = self.sensor_df.iloc[:, -1].values
            self.sensor_features = self.sensor_df.iloc[:, :100].values
        else:
            self.sensor_df = None
            self.sensor_labels = np.array([])
            self.sensor_features = np.array([])

        self.video_paths = []
        self.labels = []

        for class_idx, mapping in self.class_map.items():
            folder_path = os.path.join(video_dir, mapping['video_folder'])
            videos = glob.glob(os.path.join(folder_path, '*.avi'))
            for v in videos:
                self.video_paths.append(v)
                self.labels.append(class_idx)

    def __len__(self):
        return len(self.video_paths)

    def _get_sensor_tensor(self, target_sensor_label):
        if len(self.sensor_labels) > 0:
            valid_indices = np.where(self.sensor_labels == target_sensor_label)[0]
            if len(valid_indices) > 0:
                chosen_idx = np.random.choice(valid_indices)
                features = self.sensor_features[chosen_idx]
            else:
                features = np.zeros(100, dtype=np.float32)
        else:
            features = np.zeros(100, dtype=np.float32)
        return self.sensor_transform(features)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        v_tensor = self.video_transform(video_path)

        target_sensor_label = self.class_map[label]['sensor_label']
        s_tensor = self._get_sensor_tensor(target_sensor_label)

        return v_tensor, s_tensor, label
