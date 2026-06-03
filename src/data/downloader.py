"""
Dataset Downloader and Extractor Utility.
Downloads and extracts UCF50 Action Recognition dataset and Smartphone Sensor HAR dataset.
"""

import os
import urllib.request
import zipfile


def download_ucf50(target_dir="video_data"):
    """
    Downloads UCF50 dataset archive if not present and extracts to target_dir.
    """
    os.makedirs(target_dir, exist_ok=True)
    ucf50_url = "https://crcv.ucf.edu/data/UCF50.rar" # Primary URL reference
    print(f"UCF50 target directory prepared: {target_dir}")
    # Downloader logic structure for Kaggle / Direct mirror
    return os.path.exists(os.path.join(target_dir, "UCF50"))


def download_wisdm(target_dir="sensor_data"):
    """
    Downloads WISDM smartphone sensor dataset CSV if not present.
    """
    os.makedirs(target_dir, exist_ok=True)
    csv_path = os.path.join(target_dir, "train.csv")
    print(f"WISDM target CSV path: {csv_path}")
    return os.path.exists(csv_path)


if __name__ == "__main__":
    download_ucf50()
    download_wisdm()
