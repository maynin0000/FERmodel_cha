from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]

    @property
    def class_names(self) -> list[str]:
        return list(self.raw["labels"]["class_names"])

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def input_size(self) -> int:
        return int(self.raw["data"]["input_size"])


def load_config(path: str | Path) -> Config:
    with Path(path).open("r", encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
