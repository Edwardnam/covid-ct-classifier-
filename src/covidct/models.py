"""Model zoo: a small from-scratch CNN baseline plus transfer-learning backbones."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

NUM_CLASSES = 2


class SimpleCNN(nn.Module):
    """Four conv blocks + global average pooling. A sanity-check baseline, ~0.4M params."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, pretrained: bool = True, freeze_backbone: bool = False, dropout: float = 0.3,
                num_classes: int = NUM_CLASSES) -> nn.Module:
    name = name.lower()
    if name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, dropout=dropout)

    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
        return model

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        return model

    raise ValueError(f"Unknown model: {name}. Choose simple_cnn, resnet50 or efficientnet_b0.")


def gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """The last convolutional block, which Grad-CAM hooks into."""
    name = name.lower()
    if name == "simple_cnn":
        return model.features[-1]
    if name == "resnet50":
        return model.layer4[-1]
    if name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(name)
