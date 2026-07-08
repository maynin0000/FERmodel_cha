from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import cv2

sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.chdir(PROJECT_ROOT)

from fer_model.config import load_config
from fer_model.labels import remap_label
from fer_model.preprocessing import MediaPipeFaceAligner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare aligned FER dataset and CSV files.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="test")
    return parser.parse_args()


def iter_images(split_dir: Path, extensions: set[str]):
    for label_dir in sorted(split_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        for image_path in sorted(label_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in extensions:
                yield image_path, label_dir.name


def prepare_split(
    source_dir: Path,
    output_root: Path,
    csv_path: Path,
    split_name: str,
    label_remap: dict[str, str],
    aligner: MediaPipeFaceAligner,
    extensions: set[str],
) -> dict[str, int]:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    stats = {"total": 0, "saved": 0, "dropped": 0}

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["relative_path", "label"])
        writer.writeheader()

        for image_path, raw_label in iter_images(source_dir, extensions):
            stats["total"] += 1
            target_label = remap_label(raw_label, label_remap)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            processed = aligner.process(image)
            if processed is None:
                stats["dropped"] += 1
                continue

            relative_path = Path(split_name) / target_label / image_path.name
            save_path = output_root / relative_path
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), processed)
            writer.writerow({"relative_path": relative_path.as_posix(), "label": target_label})
            stats["saved"] += 1

    return stats


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    raw = cfg.raw
    data_cfg = raw["data"]
    preprocessing_cfg = data_cfg["preprocessing"]

    raw_root = Path(data_cfg["raw_image_root"])
    processed_root = Path(data_cfg["processed_image_root"])
    extensions = {ext.lower() for ext in preprocessing_cfg["supported_extensions"]}
    aligner = MediaPipeFaceAligner(
        input_size=cfg.input_size,
        padding_ratio=float(preprocessing_cfg["padding_ratio"]),
        fallback_to_resize=bool(preprocessing_cfg["fallback_to_resize"]),
    )

    try:
        train_stats = prepare_split(
            source_dir=raw_root / args.train_split,
            output_root=processed_root,
            csv_path=Path(data_cfg["train_csv"]),
            split_name="train",
            label_remap=raw["labels"]["remap"],
            aligner=aligner,
            extensions=extensions,
        )
        val_stats = prepare_split(
            source_dir=raw_root / args.val_split,
            output_root=processed_root,
            csv_path=Path(data_cfg["val_csv"]),
            split_name="val",
            label_remap=raw["labels"]["remap"],
            aligner=aligner,
            extensions=extensions,
        )
    finally:
        aligner.close()

    print(f"train: {train_stats}")
    print(f"val: {val_stats}")
    print("Dataset preprocessing and CSV generation complete.")


if __name__ == "__main__":
    main()
