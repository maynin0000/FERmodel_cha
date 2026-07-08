from __future__ import annotations


def remap_label(raw_label: str, remap: dict[str, str]) -> str:
    key = raw_label.strip().lower()
    if key not in remap:
        raise KeyError(f"Unsupported raw label: {raw_label}")
    return remap[key]


def build_label_to_index(class_names: list[str]) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(class_names)}
