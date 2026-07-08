from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.chdir(PROJECT_ROOT)

from fer_model.config import load_config
from fer_model.dataset import ExpressionCsvDataset
from fer_model.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight FER model.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count for smoke tests.")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch for quick checks.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights download/use.")
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, train: bool, max_batches: int | None = None) -> tuple[float, float]:
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0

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
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += images.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    raw = cfg.raw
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

    train_loader = DataLoader(train_ds, batch_size=raw["train"]["batch_size"], shuffle=True, num_workers=raw["train"]["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=raw["train"]["batch_size"], shuffle=False, num_workers=raw["train"]["num_workers"])

    model = build_model(
        raw["model"]["backbone"],
        cfg.num_classes,
        pretrained=False if args.no_pretrained else raw["model"]["pretrained"],
        dropout=raw["model"]["dropout"],
    ).to(device)

    class_weights = torch.ones(cfg.num_classes, dtype=torch.float32)
    if "neutral" in cfg.class_names:
        class_weights[cfg.class_names.index("neutral")] = float(raw["train"]["neutral_weight"])
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=raw["train"]["learning_rate"], weight_decay=raw["train"]["weight_decay"])

    output_dir = Path(raw["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0

    epochs = args.epochs if args.epochs is not None else raw["train"]["epochs"]
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True, max_batches=args.max_batches)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False, max_batches=args.max_batches)
        print(f"epoch={epoch} train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": model.state_dict(), "class_names": cfg.class_names, "config": raw}, output_dir / "best.pt")


if __name__ == "__main__":
    main()
