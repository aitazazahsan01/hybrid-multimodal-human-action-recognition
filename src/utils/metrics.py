"""
Classification Metrics Computation Utilities.
"""

from sklearn.metrics import classification_report, confusion_matrix
import numpy as np


def compute_classification_metrics(y_true, y_pred, class_names=None):
    """
    Computes overall accuracy, confusion matrix, and detailed classification report.
    """
    acc = np.mean(np.array(y_true) == np.array(y_pred)) * 100.0
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "classification_report": report
    }
