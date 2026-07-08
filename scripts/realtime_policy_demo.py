from __future__ import annotations

import numpy as np

from fer_model.smoothing import EmaSmoother, TriggerPolicy


def main() -> None:
    class_names = ["positive", "neutral", "surprise", "negative"]
    positive_index = class_names.index("positive")
    smoother = EmaSmoother(alpha=0.45)
    trigger = TriggerPolicy(class_index=positive_index, window=15, min_hits=10, min_confidence=0.70)

    for frame_idx in range(30):
        raw_probs = np.random.dirichlet([4.0, 2.0, 0.5, 0.3]).astype(np.float32)
        probs = smoother.update(raw_probs)
        pred = int(np.argmax(probs))
        conf = float(probs[pred])
        should_trigger = trigger.update(pred, conf)
        print(frame_idx, class_names[pred], f"{conf:.3f}", "trigger" if should_trigger else "")


if __name__ == "__main__":
    main()
