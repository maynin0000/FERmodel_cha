from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support


def accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
    if targets.size == 0:
        return 0.0
    return float((predictions == targets).mean())


def build_confusion_matrix(predictions: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    labels = list(range(num_classes))
    return confusion_matrix(targets, predictions, labels=labels)


def macro_f1(predictions: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    labels = list(range(num_classes))
    _, _, f1, _ = precision_recall_fscore_support(
        targets,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    return float(f1)


def build_classification_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    class_names: list[str],
) -> dict:
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=labels,
        zero_division=0,
    )
    report = classification_report(
        targets,
        predictions,
        labels=labels,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    return {
        "accuracy": accuracy(predictions, targets),
        "macro_f1": float(np.mean(f1)) if f1.size else 0.0,
        "per_class": {
            class_name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, class_name in enumerate(class_names)
        },
        "classification_report": report,
        "confusion_matrix": build_confusion_matrix(predictions, targets, len(class_names)).tolist(),
    }
