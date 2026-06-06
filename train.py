"""
CLI Entry Point for Training Multimodal Hybrid HAR Model.
"""

import argparse
import os
import yaml
import torch
from torch.utils.data import DataLoader, random_split

from src.data.dataset import DualMultimodalDataset
from src.models.hybrid_har import MultimodalHybridHAR
from src.training.trainer import Trainer
from src.utils.visualization import plot_learning_curves
from src.utils.logger import setup_logger

logger = setup_logger("TrainCLI")


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train Multimodal Hybrid HAR Model")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    config = load_config(args.config) if os.path.exists(args.config) else {}
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})

    video_dir = data_cfg.get("video_dir", "video_data/UCF50")
    sensor_csv = data_cfg.get("sensor_csv", "sensor_data/train.csv")
    num_frames = data_cfg.get("num_frames", 16)
    batch_size = train_cfg.get("batch_size", 8)

    logger.info("Initializing Multimodal Dataset...")
    dataset = DualMultimodalDataset(video_dir=video_dir, sensor_csv_path=sensor_csv, num_frames=num_frames)

    if len(dataset) == 0:
        logger.warning("No video samples found in video_dir. Mock initialization mode.")
        return

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = MultimodalHybridHAR(
        num_classes=model_cfg.get("num_classes", 6),
        d_model=model_cfg.get("d_model", 256),
        num_frames=num_frames
    )

    trainer = Trainer(model, train_loader, val_loader, train_cfg)
    history = trainer.fit()

    plot_path = os.path.join(train_cfg.get("checkpoint_dir", "HAR_Checkpoints"), "learning_curves.png")
    plot_learning_curves(history, save_path=plot_path)
    logger.info(f"Training completed. Learning curves saved to {plot_path}")


if __name__ == "__main__":
    main()
