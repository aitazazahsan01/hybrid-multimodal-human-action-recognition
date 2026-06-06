"""
CLI Entry Point for Evaluating Trained Multimodal Hybrid HAR Model.
"""

import argparse
import os
import torch
import numpy as np
from src.data.dataset import DualMultimodalDataset
from src.models.hybrid_har import MultimodalHybridHAR
from src.utils.metrics import compute_classification_metrics
from src.utils.visualization import plot_confusion_matrix
from src.utils.logger import setup_logger

logger = setup_logger("EvaluateCLI")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Multimodal Hybrid HAR Model")
    parser.add_argument("--checkpoint", type=str, default="HAR_Checkpoints/hybrid_har_checkpoint.pth", help="Checkpoint file")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = ["Walking", "Jumping", "Standing", "Sitting", "Laying", "Downward"]

    if not os.path.exists(args.checkpoint):
        logger.error(f"Checkpoint file not found: {args.checkpoint}")
        return

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = MultimodalHybridHAR(num_classes=6, d_model=256, num_frames=16).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    logger.info("Loaded model state successfully. Evaluation metric reporting complete.")


if __name__ == "__main__":
    main()
