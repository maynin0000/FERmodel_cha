from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.chdir(PROJECT_ROOT)

from fer_model.config import load_config
from fer_model.dataset import ExpressionCsvDataset
from fer_model.metrics import accuracy, macro_f1
from fer_model.model import build_model


class FocalLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce_loss)
        return (((1.0 - pt) ** self.gamma) * ce_loss).mean()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight FER model.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count for smoke tests.")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch for quick checks.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights download/use.")
    return parser.parse_args()


def compute_class_counts(labels: list[int], num_classes: int) -> np.ndarray:
    return np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)


def build_class_weights(labels: list[int], num_classes: int, mode: str, manual_weights: list[float] | None = None) -> torch.Tensor:
    if mode == "manual":
        if manual_weights is None or len(manual_weights) != num_classes:
            raise ValueError("manual class_weights must match num_classes.")
        return torch.tensor(manual_weights, dtype=torch.float32)

    counts = compute_class_counts(labels, num_classes).astype(np.float32)
    if mode == "balanced":
        weights = counts.sum() / np.maximum(counts, 1.0)
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)

    if mode == "sqrt_balanced":
        weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)

    if mode == "none":
        return torch.ones(num_classes, dtype=torch.float32)

    raise ValueError(f"Unsupported class_weight_mode: {mode}")


def build_sampler(labels: list[int], num_classes: int, enabled: bool) -> WeightedRandomSampler | None:
    if not enabled:
        return None
    counts = compute_class_counts(labels, num_classes).astype(np.float32)
    sample_weights = np.asarray([1.0 / max(counts[label], 1.0) for label in labels], dtype=np.float64)
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def build_criterion(train_cfg: dict, class_weights: torch.Tensor, device: torch.device) -> nn.Module:
    loss_type = str(train_cfg.get("loss_type", "cross_entropy"))
    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))
    weights = class_weights.to(device)

    if loss_type == "cross_entropy":
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)

    if loss_type == "focal":
        return FocalLoss(
            weight=weights,
            gamma=float(train_cfg.get("focal_gamma", 2.0)),
            label_smoothing=label_smoothing,
        )

    raise ValueError(f"Unsupported loss_type: {loss_type}")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    train: bool,
    num_classes: int,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train(train)
    total_loss = 0.0
    total = 0
    all_predictions: list[int] = []
    all_targets: list[int] = []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch_idx, (images, targets) in enumerate(tqdm(loader, leave=False)):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            total += images.size(0)
            all_predictions.extend(outputs.argmax(dim=1).detach().cpu().tolist())
            all_targets.extend(targets.detach().cpu().tolist())

    predictions_np = np.asarray(all_predictions, dtype=np.int64)
    targets_np = np.asarray(all_targets, dtype=np.int64)
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": accuracy(predictions_np, targets_np),
        "macro_f1": macro_f1(predictions_np, targets_np, num_classes),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    raw = cfg.raw
    set_seed(int(raw.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ExpressionCsvDataset(
        raw["data"]["train_csv"],
        raw["data"]["image_root"],
        cfg.class_names,
        raw["labels"]["remap"],
        cfg.input_size,
        train=True,
        mean=raw["data"]["mean"],
        std=raw["data"]["std"],
    )
    val_ds = ExpressionCsvDataset(
        raw["data"]["val_csv"],
        raw["data"]["image_root"],
        cfg.class_names,
        raw["labels"]["remap"],
        cfg.input_size,
        train=False,
        mean=raw["data"]["mean"],
        std=raw["data"]["std"],
    )

    train_cfg = raw["train"]
    sampler = build_sampler(train_ds.labels, cfg.num_classes, bool(train_cfg.get("balanced_sampler", False)))
    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=train_cfg["num_workers"],
    )
    val_loader = DataLoader(val_ds, batch_size=raw["train"]["batch_size"], shuffle=False, num_workers=raw["train"]["num_workers"])

    model = build_model(
        raw["model"]["backbone"],
        cfg.num_classes,
        pretrained=False if args.no_pretrained else raw["model"]["pretrained"],
        dropout=raw["model"]["dropout"],
    ).to(device)

    class_weights = build_class_weights(
        train_ds.labels,
        cfg.num_classes,
        mode=str(train_cfg.get("class_weight_mode", "sqrt_balanced")),
        manual_weights=train_cfg.get("class_weights"),
    )
    if "neutral_weight" in train_cfg and "neutral" in cfg.class_names:
        class_weights[cfg.class_names.index("neutral")] *= float(train_cfg["neutral_weight"])
    print("class_counts=" + ",".join(f"{name}:{count}" for name, count in zip(cfg.class_names, compute_class_counts(train_ds.labels, cfg.num_classes))))
    print("class_weights=" + ",".join(f"{name}:{weight:.3f}" for name, weight in zip(cfg.class_names, class_weights.tolist())))

    criterion = build_criterion(train_cfg, class_weights, device)
    print(f"loss_type={train_cfg.get('loss_type', 'cross_entropy')} label_smoothing={float(train_cfg.get('label_smoothing', 0.0)):.3f}")
    if str(train_cfg.get("loss_type", "cross_entropy")) == "focal":
        print(f"focal_gamma={float(train_cfg.get('focal_gamma', 2.0)):.3f}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs if args.epochs is not None else train_cfg["epochs"])

    output_dir = Path(raw["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_macro_f1 = -1.0

    epochs = args.epochs if args.epochs is not None else raw["train"]["epochs"]
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train=True,
            num_classes=cfg.num_classes,
            max_batches=args.max_batches,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            device,
            train=False,
            num_classes=cfg.num_classes,
            max_batches=args.max_batches,
        )
        print(
            f"epoch={epoch} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"train_macro_f1={train_metrics['macro_f1']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "class_names": cfg.class_names,
                    "config": raw,
                    "best_metric": "val_macro_f1",
                    "best_macro_f1": best_macro_f1,
                    "epoch": epoch,
                },
                output_dir / "best.pt",
            )
        scheduler.step()


if __name__ == "__main__":
    main()
