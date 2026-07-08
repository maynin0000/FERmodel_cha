from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.chdir(PROJECT_ROOT)

from fer_model.config import load_config
from fer_model.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PyTorch and ONNX outputs.")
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

    sample = torch.randn(1, 3, cfg.input_size, cfg.input_size)
    with torch.no_grad():
        torch_logits = model(sample).numpy()

    session = ort.InferenceSession(raw["export"]["onnx_path"], providers=["CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"input": sample.numpy().astype(np.float32)})[0]

    max_diff = np.max(np.abs(torch_logits - onnx_logits))
    print(f"max_abs_diff={max_diff:.8f}")


if __name__ == "__main__":
    main()
