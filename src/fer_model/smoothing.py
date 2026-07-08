from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


class EmaSmoother:
    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        self.alpha = alpha
        self.value: np.ndarray | None = None

    def update(self, probs: np.ndarray) -> np.ndarray:
        probs = probs.astype(np.float32)
        if self.value is None:
            self.value = probs
        else:
            self.value = self.alpha * probs + (1.0 - self.alpha) * self.value
        return self.value


@dataclass
class TriggerPolicy:
    class_index: int
    window: int = 15
    min_hits: int = 10
    min_confidence: float = 0.70
    history: deque[tuple[int, float]] = field(default_factory=deque)

    def update(self, predicted_index: int, confidence: float) -> bool:
        self.history.append((predicted_index, confidence))
        while len(self.history) > self.window:
            self.history.popleft()

        hits = [conf for idx, conf in self.history if idx == self.class_index]
        if len(hits) < self.min_hits:
            return False
        return float(np.mean(hits)) >= self.min_confidence
