"""
Visualization Utilities for Learning Curves and Confusion Matrix.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns


def plot_learning_curves(history, save_path="learning_curves.png"):
    """
    Plots training & validation loss and validation accuracy.
    """
    epochs_range = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(12, 5))

    # Plot 1: Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history['train_loss'], label='Training Loss', marker='o')
    plt.plot(epochs_range, history['val_loss'], label='Validation Loss', marker='x')
    plt.title('Training and Validation Loss', fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Plot 2: Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history['val_acc'], label='Validation Accuracy', color='green', marker='s')
    plt.title('Validation Accuracy over Epochs', fontweight='bold')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix(cm, class_names, save_path="confusion_matrix.png"):
    """
    Plots and saves seaborn heatmap confusion matrix.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Multimodal Hybrid HAR Confusion Matrix', fontweight='bold')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path)
    plt.close()
