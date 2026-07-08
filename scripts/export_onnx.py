from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.chdir(PROJECT_ROOT)

from fer_model.config import load_config
from fer_model.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export FER checkpoint to ONNX.")
    parser.add_argument("--config", default="configs/default.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    raw = cfg.raw

    checkpoint = torch.load(raw["export"]["checkpoint"], map_location="cpu")
    model = build_model(raw["model"]["backbone"], cfg.num_classes, pretrained=False, dropout=raw["model"]["dropout"])
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dummy = torch.randn(1, 3, cfg.input_size, cfg.input_size)
    torch.onnx.export(
        model,
        dummy,
        raw["export"]["onnx_path"],
        input_names=["input"],
        output_names=["logits"],
        opset_version=int(raw["export"]["opset"]),
        dynamic_axes=None,
    )
    print(f"Exported ONNX: {raw['export']['onnx_path']}")


if __name__ == "__main__":
    main()
