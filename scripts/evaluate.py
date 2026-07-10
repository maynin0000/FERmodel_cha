from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.chdir(PROJECT_ROOT)

from fer_model.config import load_config
from fer_model.dataset import ExpressionCsvDataset
from fer_model.metrics import build_classification_metrics
from fer_model.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained FER checkpoint.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override evaluation batch size.")
    parser.add_argument("--hard-error-top-n", type=int, default=None, help="Override hard-error sample count.")
    return parser.parse_args()


def collect_predictions(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    confidences: list[float] = []
    with torch.no_grad():
        for images, batch_targets in tqdm(loader, leave=False):
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            batch_confidences, batch_predictions = probs.max(dim=1)
            predictions.extend(batch_predictions.cpu().tolist())
            confidences.extend(batch_confidences.cpu().tolist())
            targets.extend(batch_targets.cpu().tolist())
    return (
        np.asarray(predictions, dtype=np.int64),
        np.asarray(targets, dtype=np.int64),
        np.asarray(confidences, dtype=np.float32),
    )


def save_confusion_matrix_csv(path: Path, matrix: list[list[int]], class_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *class_names])
        for class_name, row in zip(class_names, matrix):
            writer.writerow([class_name, *row])


def save_misclassified_csv(
    path: Path,
    image_paths: list[Path],
    predictions: np.ndarray,
    targets: np.ndarray,
    confidences: np.ndarray,
    class_names: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "target", "prediction", "confidence"])
        for image_path, prediction, target, confidence in zip(image_paths, predictions, targets, confidences):
            if int(prediction) == int(target):
                continue
            writer.writerow(
                [
                    image_path.as_posix(),
                    class_names[int(target)],
                    class_names[int(prediction)],
                    f"{float(confidence):.6f}",
                ]
            )


def save_hard_errors(
    image_paths: list[Path],
    predictions: np.ndarray,
    targets: np.ndarray,
    confidences: np.ndarray,
    class_names: list[str],
    output_dir: Path,
    top_n: int,
) -> Path:
    hard_error_dir = output_dir / "hard_errors"
    hard_error_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"hard_errors_top{top_n}.csv"

    wrong_indices = np.where(predictions != targets)[0]
    if wrong_indices.size == 0:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["original_path", "target", "prediction", "confidence", "copied_file"])
        return csv_path

    sorted_indices = wrong_indices[np.argsort(confidences[wrong_indices])[::-1]][:top_n]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["original_path", "target", "prediction", "confidence", "copied_file"])
        for rank, index in enumerate(sorted_indices, start=1):
            source_path = image_paths[int(index)]
            target_name = class_names[int(targets[index])]
            prediction_name = class_names[int(predictions[index])]
            confidence = float(confidences[index])
            copied_name = (
                f"{rank:04d}_pred_{prediction_name}_{confidence:.2f}"
                f"_true_{target_name}_{source_path.name}"
            )
            destination_path = hard_error_dir / copied_name
            shutil.copy2(source_path, destination_path)
            writer.writerow(
                [
                    source_path.as_posix(),
                    target_name,
                    prediction_name,
                    f"{confidence:.6f}",
                    destination_path.as_posix(),
                ]
            )

    return csv_path


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    raw = cfg.raw
    eval_cfg = raw.get("eval", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Path(args.checkpoint or raw["export"]["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = list(checkpoint.get("class_names", cfg.class_names))

    dataset = ExpressionCsvDataset(
        raw["data"]["val_csv"],
        raw["data"]["image_root"],
        class_names,
        raw["labels"]["remap"],
        cfg.input_size,
        train=False,
        mean=raw["data"]["mean"],
        std=raw["data"]["std"],
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size or raw["train"]["batch_size"],
        shuffle=False,
        num_workers=raw["train"]["num_workers"],
    )

    model = build_model(
        raw["model"]["backbone"],
        len(class_names),
        pretrained=False,
        dropout=raw["model"]["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])

    predictions, targets, confidences = collect_predictions(model, loader, device)
    metrics = build_classification_metrics(predictions, targets, class_names)
    metrics["checkpoint"] = str(checkpoint_path)
    metrics["num_samples"] = int(targets.size)

    output_dir = Path(raw["train"]["output_dir"])
    report_path = Path(eval_cfg.get("report_path", output_dir / "eval_report.json"))
    confusion_path = Path(eval_cfg.get("confusion_matrix_path", output_dir / "confusion_matrix.csv"))
    misclassified_path = Path(eval_cfg.get("misclassified_path", output_dir / "misclassified.csv"))
    hard_error_top_n = args.hard_error_top_n if args.hard_error_top_n is not None else int(eval_cfg.get("hard_error_top_n", 500))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    save_confusion_matrix_csv(confusion_path, metrics["confusion_matrix"], class_names)
    save_misclassified_csv(misclassified_path, dataset.paths, predictions, targets, confidences, class_names)
    hard_error_csv_path = save_hard_errors(
        dataset.paths,
        predictions,
        targets,
        confidences,
        class_names,
        output_dir,
        top_n=hard_error_top_n,
    )

    print(f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")
    for class_name, class_metrics in metrics["per_class"].items():
        print(
            f"{class_name}: "
            f"precision={class_metrics['precision']:.4f} "
            f"recall={class_metrics['recall']:.4f} "
            f"f1={class_metrics['f1']:.4f} "
            f"support={class_metrics['support']}"
        )
    print(f"Saved report: {report_path}")
    print(f"Saved confusion matrix: {confusion_path}")
    print(f"Saved misclassified samples: {misclassified_path}")
    print(f"Saved hard-error samples: {output_dir / 'hard_errors'}")
    print(f"Saved hard-error CSV: {hard_error_csv_path}")


if __name__ == "__main__":
    main()
