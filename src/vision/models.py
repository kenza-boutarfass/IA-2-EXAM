"""Architectures PyTorch pour la reconnaissance des 8 éléments architecturaux (Contrainte C3, F2, F3).

Contient :
1. `HeritageCNNFromScratch` : Réseau convolutif résiduel conçu et initialisé 100 % à partir de zéro
   (sans aucun poids externe), doté de 4 étages résiduels Conv-BN-SiLU + Squeeze-and-Excitation léger
   + Global Average Pooling + Dropout, conçu pour converger au-delà de F1 macro >= 0.70 sur AHE-8 en < 20 min sur T4.
2. `PretrainedHeritageClassifier` : Modèle pré-entraîné sur ImageNet (`resnet50` par défaut ou `efficientnet_b0`)
   avec tête régularisée et API de gel/dégel du backbone pour un fine-tuning en 2 phases visant F1 macro >= 0.88.

Les deux modèles exposent la propriété uniforme `target_conv_layer` utilisée par Grad-CAM (`F3`) à la Tâche 04.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
from torchvision import models

from src.vision.data_pipeline import CANONICAL_8_CLASSES


class _ChannelSEBlock(nn.Module):
    """Attention par canal légère (Squeeze-and-Excitation) conçue from scratch pour aider sur les textures."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(self.pool(x)).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class _ResidualConvBlock(nn.Module):
    """Bloc résiduel Conv3x3-BN-SiLU-Conv3x3-BN + SE + raccourci 1x1 si changement de dimension."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = _ChannelSEBlock(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + identity)
        return out


class HeritageCNNFromScratch(nn.Module):
    """CNN résiduel PyTorch entraîné intégralement from scratch (Contrainte C3 — objectif F1 >= 0.70)."""

    architecture_name: str = "cnn_scratch"

    def __init__(
        self,
        num_classes: int = len(CANONICAL_8_CLASSES),
        base_channels: int = 48,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        # Stem 224x224 -> 56x56
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # 4 étages résiduels : 56x56 -> 28x28 -> 14x14 -> 7x7
        self.stage1 = nn.Sequential(
            _ResidualConvBlock(c1, c1, stride=1),
            _ResidualConvBlock(c1, c1, stride=1),
        )
        self.stage2 = nn.Sequential(
            _ResidualConvBlock(c1, c2, stride=2),
            _ResidualConvBlock(c2, c2, stride=1),
        )
        self.stage3 = nn.Sequential(
            _ResidualConvBlock(c2, c3, stride=2),
            _ResidualConvBlock(c3, c3, stride=1),
        )
        self.stage4 = nn.Sequential(
            _ResidualConvBlock(c3, c4, stride=2),
            _ResidualConvBlock(c4, c4, stride=1),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(c4),
            nn.Dropout(p=dropout),
            nn.Linear(c4, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialisation Kaiming explicite garantissant qu'aucun poids pré-entraîné n'est utilisé."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @property
    def target_conv_layer(self) -> nn.Module:
        """Dernier bloc convolutif spatial (7x7) observé par Grad-CAM (`F3`)."""
        return self.stage4[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head(x)


class PretrainedHeritageClassifier(nn.Module):
    """Classifieur basé sur un backbone Torchvision pré-entraîné (Contrainte C3 — objectif F1 >= 0.88)."""

    SUPPORTED_BACKBONES: Tuple[str, ...] = ("resnet50", "resnet18", "efficientnet_b0")

    def __init__(
        self,
        backbone_name: str = "resnet50",
        num_classes: int = len(CANONICAL_8_CLASSES),
        pretrained: bool = True,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if backbone_name not in self.SUPPORTED_BACKBONES:
            raise ValueError(
                f"Backbone non supporté : {backbone_name!r}. Choix : {self.SUPPORTED_BACKBONES}"
            )

        self.backbone_name = backbone_name
        self.architecture_name = f"pretrained_{backbone_name}"
        self.num_classes = num_classes

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            net = models.resnet50(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            self.backbone = net
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet18(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            self.backbone = net
        else:  # efficientnet_b0
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            in_features = net.classifier[1].in_features
            net.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            self.backbone = net

    @property
    def target_conv_layer(self) -> nn.Module:
        """Dernière couche convolutive spatiale du backbone pour Grad-CAM (`F3`)."""
        if self.backbone_name in {"resnet50", "resnet18"}:
            return self.backbone.layer4[-1]
        return self.backbone.features[-1]

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Gèle ou dégèle l'extracteur de caractéristiques tout en gardant la tête entraînable."""
        head_module = (
            self.backbone.fc
            if self.backbone_name in {"resnet50", "resnet18"}
            else self.backbone.classifier
        )
        for param in self.backbone.parameters():
            param.requires_grad = trainable
        for param in head_module.parameters():
            param.requires_grad = True

    def parameter_groups(
        self, backbone_lr: float = 1e-4, head_lr: float = 1e-3
    ) -> Iterable[Dict[str, object]]:
        """Fournit deux groupes de taux d'apprentissage (fine-tuning différentiel)."""
        head_module = (
            self.backbone.fc
            if self.backbone_name in {"resnet50", "resnet18"}
            else self.backbone.classifier
        )
        head_ids = {id(p) for p in head_module.parameters()}
        backbone_params = [
            p for p in self.backbone.parameters() if id(p) not in head_ids and p.requires_grad
        ]
        head_params = [p for p in head_module.parameters() if p.requires_grad]
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr})
        return groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Compte les paramètres totaux et entraînables d'un modèle PyTorch (utile pour le tableau C3)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def build_vision_model(
    model_kind: str,
    num_classes: int = len(CANONICAL_8_CLASSES),
    pretrained: bool = True,
    dropout: float = 0.30,
) -> nn.Module:
    """Fabrique unifiée permettant d'instancier le CNN from scratch ou le modèle pré-entraîné."""
    normalized = model_kind.strip().lower()
    if normalized in {"cnn_scratch", "scratch"}:
        return HeritageCNNFromScratch(num_classes=num_classes, dropout=dropout)
    if normalized in {"resnet50", "pretrained_resnet50"}:
        return PretrainedHeritageClassifier(
            backbone_name="resnet50", num_classes=num_classes, pretrained=pretrained, dropout=dropout
        )
    if normalized in {"resnet18", "pretrained_resnet18"}:
        return PretrainedHeritageClassifier(
            backbone_name="resnet18", num_classes=num_classes, pretrained=pretrained, dropout=dropout
        )
    if normalized in {"efficientnet_b0", "pretrained_efficientnet_b0"}:
        return PretrainedHeritageClassifier(
            backbone_name="efficientnet_b0",
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
        )
    raise ValueError(f"Type de modèle vision inconnu : {model_kind!r}")
