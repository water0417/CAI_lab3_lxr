"""CIFAR models. Attention is applied to residual branches before addition."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import (MobileNet_V3_Small_Weights, ResNet18_Weights,
                                mobilenet_v3_small, resnet18)
from torchvision.models.resnet import BasicBlock, ResNet


class SE(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, max(4, channels // reduction), 1),
                                 nn.ReLU(), nn.Conv2d(max(4, channels // reduction), channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.net(x)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(channels, max(4, channels // reduction), 1), nn.ReLU(),
                                 nn.Conv2d(max(4, channels // reduction), channels, 1))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        weight = self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True))
        x = x * weight.sigmoid()
        return x * self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)).sigmoid()


class AttentionBlock(BasicBlock):
    attention_type = "se"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attention = (SE if self.attention_type == "se" else CBAM)(self.conv2.out_channels)

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.attention(self.bn2(self.conv2(out)))
        return self.relu(out + identity)


class SEBlock(AttentionBlock):
    attention_type = "se"


class CBAMBlock(AttentionBlock):
    attention_type = "cbam"


class SimpleCNN(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        layers = []
        previous = 3
        for channels in [64, 128, 256]:
            for j in range(2):
                layers.extend([nn.Conv2d(previous if j == 0 else channels, channels, 3, padding=1, bias=False),
                               nn.BatchNorm2d(channels), nn.ReLU()])
            layers.append(nn.MaxPool2d(2))
            previous = channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, 10))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)).flatten(1))


def build_model(config):
    name = config["model"]
    pretrained = config.get("pretrained", False)
    if name == "cnn":
        if pretrained:
            raise ValueError("Custom CNN has no external pretrained weights")
        return SimpleCNN(config.get("dropout", .3))
    if name == "resnet18":
        attention = config.get("attention", "none")
        if attention == "none":
            model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        else:
            model = ResNet(SEBlock if attention == "se" else CBAMBlock, [2, 2, 2, 2])
            if pretrained:
                # Only newly added attention/classifier tensors may be missing.
                result = model.load_state_dict(ResNet18_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True), strict=False)
                assert not result.unexpected_keys
                assert all("attention" in k for k in result.missing_keys)
        # Preserve all pretrained 7x7 coefficients in matched transfer experiments.
        stem = config.get("stem", "cifar3")
        if pretrained and stem != "transfer7":
            raise ValueError("Pretrained ResNet must preserve transfer7 stem")
        if stem == "cifar3":
            model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        elif stem == "transfer7":
            model.conv1.stride = (1, 1)
        else:
            raise ValueError(stem)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, 10)
        return model
    if name == "mobilenet":
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        model.features[0][0].stride = (1, 1)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 10)
        return model
    raise ValueError(name)


def cam_layer(model):
    if isinstance(model, SimpleCNN):
        return model.features[-2]
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    return model.features[-1]
