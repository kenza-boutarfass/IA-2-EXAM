"""Explicabilité Grad-CAM en PyTorch pur (Exigence F3).

Implémente Gradient-weighted Class Activation Mapping (Selvaraju et al., ICCV 2017) :
- Capture des activations A^k et gradients d(y^c)/d(A^k) sur `model.target_conv_layer`
  via `register_forward_hook` et `register_full_backward_hook`.
- Poids par canal : alpha_k = (1 / (H * W)) * sum_{i, j} d(y^c) / d(A^k_{i, j}).
- Carte brute : ReLU(sum_k alpha_k * A^k), normalisée dans [0, 1].
- Redimensionnement bilinéaire vers la résolution originale de l'image anonymisée (`C12`)
  et superposition thermique couleur OpenCV `COLORMAP_JET`.
- Nettoyage garanti des hooks via `.remove()` (ou gestionnaire de contexte `with GradCAM(...)`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass(frozen=True)
class GradCAMOutput:
    """Résultat complet d'une explication visuelle Grad-CAM (`F3`)."""

    target_class_idx: int
    heatmap_normalized: np.ndarray  # float32 (H_orig, W_orig) dans [0, 1]
    overlay_image: Image.Image  # Image PIL RGB superposée (sur image déjà floutée C12)


class GradCAM:
    """Calculateur Grad-CAM sans dépendance externe, compatible CNN scratch et ResNet/EfficientNet."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        if target_layer is None:
            if not hasattr(model, "target_conv_layer"):
                raise AttributeError(
                    "Le modèle doit exposer `target_conv_layer` ou fournir `target_layer` explicitement."
                )
            target_layer = getattr(model, "target_conv_layer")
        if not isinstance(target_layer, nn.Module):
            raise TypeError("`target_layer` doit être une instance de `torch.nn.Module`.")

        self.target_layer: nn.Module = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._backward_handle = self.target_layer.register_full_backward_hook(self._save_gradient)
        self._removed = False

    def _save_activation(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self,
        _module: nn.Module,
        _grad_input: tuple[Optional[torch.Tensor], ...],
        grad_output: tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def remove(self) -> None:
        """Détache explicitement les hooks PyTorch pour éviter toute fuite mémoire."""
        if not self._removed:
            self._forward_handle.remove()
            self._backward_handle.remove()
            self._removed = True
            self._activations = None
            self._gradients = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        base_pil_image: Image.Image,
        target_class_idx: Optional[int] = None,
        alpha_overlay: float = 0.42,
    ) -> GradCAMOutput:
        """Calcule la carte Grad-CAM pour une image `(1, 3, H, W)` et la superpose à `base_pil_image`.

        Args:
            input_tensor: Tenseur normalisé `(1, 3, 224, 224)`.
            base_pil_image: Image PIL RGB originale **déjà anonymisée** (`C12`).
            target_class_idx: Indice de la classe expliquée (par défaut `argmax` des logits).
            alpha_overlay: Poids de la carte thermique couleur dans `[0, 1]`.
        """
        if self._removed:
            raise RuntimeError("Les hooks Grad-CAM ont déjà été supprimés via `.remove()`.")
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(
                f"`input_tensor` doit avoir la forme (1, C, H, W), reçu : {tuple(input_tensor.shape)}"
            )
        if not (0.0 <= alpha_overlay <= 1.0):
            raise ValueError("`alpha_overlay` doit appartenir à [0.0, 1.0].")

        was_training = self.model.training
        self.model.eval()

        self._activations = None
        self._gradients = None

        device = next(self.model.parameters()).device
        x = input_tensor.to(device).clone().detach().requires_grad_(True)

        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            if target_class_idx is None:
                chosen_idx = int(torch.argmax(logits, dim=1).item())
            else:
                chosen_idx = int(target_class_idx)

            score = logits[0, chosen_idx]
            score.backward()

        if was_training:
            self.model.train()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Échec de capture des activations ou gradients sur `target_conv_layer`.")

        # Forme : (1, C, H_feat, W_feat)
        activations = self._activations
        gradients = self._gradients

        # alpha_k = moyenne spatiale des gradients par canal -> (1, C, 1, 1)
        alpha_k = gradients.mean(dim=(2, 3), keepdim=True)

        # Combinaison linéaire pondérée suivie de ReLU -> (1, 1, H_feat, W_feat)
        cam = F.relu((alpha_k * activations).sum(dim=1, keepdim=True))

        # Redimensionnement bilinéaire vers la taille exacte de l'image originale (W_orig, H_orig)
        orig_w, orig_h = base_pil_image.size
        cam_resized = F.interpolate(
            cam,
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )
        heatmap = cam_resized.squeeze().cpu().numpy().astype(np.float32)

        cam_min = float(heatmap.min())
        cam_max = float(heatmap.max())
        if cam_max - cam_min > 1e-8:
            heatmap = (heatmap - cam_min) / (cam_max - cam_min)
        else:
            heatmap = np.zeros((orig_h, orig_w), dtype=np.float32)

        overlay_pil = overlay_heatmap_jet(base_pil_image, heatmap, alpha=alpha_overlay)
        return GradCAMOutput(
            target_class_idx=chosen_idx,
            heatmap_normalized=heatmap,
            overlay_image=overlay_pil,
        )


def overlay_heatmap_jet(
    base_pil_image: Image.Image,
    heatmap_normalized: np.ndarray,
    alpha: float = 0.42,
) -> Image.Image:
    """Superpose une carte `[0, 1]` colorisée en `COLORMAP_JET` sur une image PIL RGB."""
    base_rgb = np.asarray(base_pil_image.convert("RGB"), dtype=np.uint8)
    clipped = np.clip(heatmap_normalized, 0.0, 1.0)
    heatmap_u8 = np.uint8(np.round(255.0 * clipped))

    jet_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)

    if jet_rgb.shape[:2] != base_rgb.shape[:2]:
        jet_rgb = cv2.resize(jet_rgb, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    blended = (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * jet_rgb.astype(np.float32)
    blended_u8 = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return Image.fromarray(blended_u8, mode="RGB")
