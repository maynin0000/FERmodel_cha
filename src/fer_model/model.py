from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_model(backbone: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    if backbone == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )
        return model

    if backbone == "shufflenet_v2_x0_5":
        weights = models.ShuffleNet_V2_X0_5_Weights.DEFAULT if pretrained else None
        model = models.shufflenet_v2_x0_5(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    raise ValueError(f"Unsupported backbone: {backbone}")
