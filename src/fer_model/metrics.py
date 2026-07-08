from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix


def accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
    return float((predictions == targets).mean())


def build_confusion_matrix(predictions: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    labels = list(range(num_classes))
    return confusion_matrix(targets, predictions, labels=labels)
