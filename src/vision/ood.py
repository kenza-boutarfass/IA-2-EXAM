"""Calibration probabiliste et détection de doute hors-distribution / OOD (Exigence F4).

Règle méthodologique stricte (Cahier des charges p. 2 & p. 5) :
- `TemperatureScaler.fit_on_val` et `OODDetector.fit_on_val` s'ajustent EXCLUSIVEMENT sur le jeu
  de validation (`split == 'val'`). Tout appel depuis un DataLoader portant un attribut `split == 'test'`
  ou issu de `fes_50` / `ood_20` est explicitement refusé.
- Lorsque le score de confiance combiné est inférieur au seuil calibré, aucune classe connue n'est
  imposée (`predicted_class = None`, `is_uncertain = True`) et un message d'avertissement en français
  rappelle que le modèle a été entraîné principalement sur le patrimoine européen (sans zellige,
  mouqarnas ni minaret).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

EUROPEAN_BIAS_WARNING_FR: str = (
    "Doute architectural détecté : l'élément photographié ne correspond pas avec une confiance "
    "suffisante aux 8 classes connues. Limite connue du modèle : l'entraînement repose sur "
    "Architectural Heritage Elements (majoritairement issu du patrimoine européen) qui ne contient "
    "ni zellige, ni mouqarnas, ni minaret marocain. Aucune classe n'est imposée ; veuillez solliciter "
    "un guide culturel pour confirmer l'identification."
)


def _guard_against_test_split(loader: DataLoader[Tuple[torch.Tensor, int]]) -> None:
    """Empêche par construction toute fuite méthodologique du jeu de test dans la calibration."""
    dataset = getattr(loader, "dataset", None)
    ds_split = getattr(dataset, "split", None)
    if ds_split is not None and str(ds_split).lower() != "val":
        raise ValueError(
            f"Interdiction méthodologique : la calibration ne peut utiliser que split='val' "
            f"(reçu split={ds_split!r}). Le jeu de test ne sert jamais au choix des seuils."
        )
    manifest_path = str(getattr(dataset, "manifest_csv", "")).lower()
    if any(forbidden in manifest_path for forbidden in ("fes_50", "ood_20", "test")):
        raise ValueError(
            f"Interdiction méthodologique : manifeste externe/test détecté ({manifest_path!r})."
        )


@torch.no_grad()
def collect_logits_and_labels(
    model: nn.Module,
    val_loader: DataLoader[Tuple[torch.Tensor, int]],
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collecte les logits et étiquettes sur un `DataLoader` de validation uniquement."""
    _guard_against_test_split(val_loader)
    resolved_device = device or next(model.parameters()).device
    model.eval()

    logits_list = []
    labels_list = []
    for inputs, targets in val_loader:
        inputs = inputs.to(resolved_device)
        out = model(inputs)
        logits_list.append(out.detach().cpu())
        labels_list.append(targets.detach().cpu())

    if not logits_list:
        raise ValueError("Le DataLoader de validation est vide.")
    return torch.cat(logits_list, dim=0), torch.cat(labels_list, dim=0)


class TemperatureScaler:
    """Calibration de confiance post-hoc par Temperature Scaling (Guo et al., ICML 2017) sur `val`."""

    def __init__(self, temperature: float = 1.0) -> None:
        if temperature <= 0.0:
            raise ValueError(f"La température doit être strictement positive, reçu : {temperature}")
        self.temperature = float(temperature)

    def scaled_probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """Applique `Softmax(logits / T)` sur un tenseur `(N, K)` ou `(K,)`."""
        return F.softmax(logits / self.temperature, dim=-1)

    def fit_on_val(
        self,
        model: nn.Module,
        val_loader: DataLoader[Tuple[torch.Tensor, int]],
        device: Optional[torch.device] = None,
        max_iter: int = 50,
    ) -> float:
        """Optimise la température $T > 0$ minimisant la NLL sur `val_loader` uniquement."""
        logits, labels = collect_logits_and_labels(model, val_loader, device=device)
        return self.fit_from_val_logits(logits, labels, max_iter=max_iter)

    def fit_from_val_logits(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        max_iter: int = 50,
    ) -> float:
        """Ajuste $T$ par L-BFGS sur les logits de validation déjà extraits."""
        if val_logits.ndim != 2 or val_logits.size(0) != val_labels.size(0):
            raise ValueError("Dimensions incohérentes entre `val_logits` et `val_labels`.")

        log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        criterion = nn.CrossEntropyLoss()
        logits_f32 = val_logits.detach().float()
        labels_long = val_labels.detach().long()

        base_loss = float(criterion(logits_f32, labels_long).item())
        optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
            loss = criterion(logits_f32 / temp, labels_long)
            loss.backward()
            return loss

        optimizer.step(_closure)
        fitted_temp = float(torch.exp(log_temp.detach()).clamp(min=0.05, max=10.0).item())
        fitted_loss = float(criterion(logits_f32 / fitted_temp, labels_long).item())

        if math.isfinite(fitted_loss) and fitted_loss <= base_loss + 1e-6:
            self.temperature = round(fitted_temp, 5)
        else:
            self.temperature = 1.0
        return self.temperature


@dataclass(frozen=True)
class OODAssessment:
    """Mesures détaillées de confiance et décision de doute (`F4`)."""

    msp: float  # Maximum Softmax Probability
    top1_top2_margin: float  # p_(1) - p_(2)
    normalized_certainty: float  # 1 - H(p) / ln(K)
    combined_score: float  # Score synthétique dans [0, 1]
    threshold: float
    is_uncertain: bool
    warning_message: Optional[str]


class OODDetector:
    """Détecteur de doute hors-classes combinant MSP, marge Top1-Top2 et certitude entropique (`F4`).

    Score combiné dans `[0, 1]` :
        S(p) = w_msp * MSP(p) + w_margin * (p_1 - p_2) + w_entropy * (1 - H(p) / ln(K))
    """

    def __init__(
        self,
        threshold: float = 0.55,
        weights: Tuple[float, float, float] = (0.45, 0.25, 0.30),
    ) -> None:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Le seuil OOD doit appartenir à [0, 1], reçu : {threshold}")
        if any(w < 0 for w in weights) or not math.isclose(sum(weights), 1.0, rel_tol=1e-5):
            raise ValueError(f"Les poids OOD doivent être positifs et sommer à 1.0, reçu : {weights}")

        self.threshold = float(threshold)
        self.weights = weights

    def compute_metrics_from_probs(self, probs: torch.Tensor) -> Dict[str, float]:
        """Calcule MSP, marge Top1-Top2, certitude entropique `1 - H(p)/ln(K)` et score combiné."""
        if probs.ndim == 2 and probs.size(0) == 1:
            p = probs.squeeze(0)
        elif probs.ndim == 1:
            p = probs
        else:
            raise ValueError(f"`probs` doit être de forme (K,) ou (1, K), reçu : {tuple(probs.shape)}")

        num_classes = p.numel()
        if num_classes < 2:
            raise ValueError("La détection OOD requiert au moins 2 classes.")

        p_clamped = p.detach().float().clamp(min=1e-12, max=1.0)
        p_clamped = p_clamped / p_clamped.sum()

        sorted_p, _ = torch.sort(p_clamped, descending=True)
        msp = float(sorted_p[0].item())
        margin = float((sorted_p[0] - sorted_p[1]).item())

        entropy = -float(torch.sum(p_clamped * torch.log(p_clamped)).item())
        max_entropy = math.log(float(num_classes))
        norm_entropy = min(1.0, max(0.0, entropy / max_entropy))
        normalized_certainty = 1.0 - norm_entropy

        w_msp, w_margin, w_cert = self.weights
        combined = w_msp * msp + w_margin * margin + w_cert * normalized_certainty
        combined = min(1.0, max(0.0, combined))

        return {
            "msp": round(msp, 6),
            "top1_top2_margin": round(margin, 6),
            "normalized_certainty": round(normalized_certainty, 6),
            "combined_score": round(combined, 6),
        }

    def assess_probabilities(self, probs: torch.Tensor) -> OODAssessment:
        """Évalue un vecteur de probabilités calibrées et décide s'il faut signaler un doute (`F4`)."""
        metrics = self.compute_metrics_from_probs(probs)
        is_uncertain = metrics["combined_score"] < self.threshold
        return OODAssessment(
            msp=metrics["msp"],
            top1_top2_margin=metrics["top1_top2_margin"],
            normalized_certainty=metrics["normalized_certainty"],
            combined_score=metrics["combined_score"],
            threshold=self.threshold,
            is_uncertain=is_uncertain,
            warning_message=EUROPEAN_BIAS_WARNING_FR if is_uncertain else None,
        )

    def fit_on_val(
        self,
        model: nn.Module,
        val_loader: DataLoader[Tuple[torch.Tensor, int]],
        scaler: Optional[TemperatureScaler] = None,
        target_id_recall: float = 0.90,
        device: Optional[torch.device] = None,
    ) -> float:
        """Calibre le seuil de confiance par quantile `(1 - target_id_recall)` sur `val` uniquement.

        Exemple : `target_id_recall = 0.90` fixe le seuil au 10e centile des prédictions correctes
        de validation, garantissant que ~90 % des exemples in-distribution connus restent au-dessus
        du seuil sans jamais observer une seule image de `AHE-test`, `Fes-50` ou `OOD-20`.
        """
        if not (0.50 <= target_id_recall < 1.0):
            raise ValueError("`target_id_recall` doit appartenir à [0.50, 1.0).")

        logits, labels = collect_logits_and_labels(model, val_loader, device=device)
        return self.fit_from_val_logits(logits, labels, scaler=scaler, target_id_recall=target_id_recall)

    def fit_from_val_logits(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        scaler: Optional[TemperatureScaler] = None,
        target_id_recall: float = 0.90,
    ) -> float:
        """Calcule le seuil par quantile des scores combinés sur les exemples de validation."""
        active_scaler = scaler or TemperatureScaler(1.0)
        probs = active_scaler.scaled_probabilities(val_logits)
        preds = torch.argmax(probs, dim=1)

        correct_mask = preds == val_labels
        selected_probs = probs[correct_mask] if int(correct_mask.sum().item()) >= 5 else probs

        scores = [
            self.compute_metrics_from_probs(selected_probs[i])["combined_score"]
            for i in range(selected_probs.size(0))
        ]
        quantile_q = 1.0 - target_id_recall
        calibrated = float(np.quantile(np.asarray(scores, dtype=np.float64), quantile_q))
        self.threshold = round(min(0.95, max(0.15, calibrated)), 5)
        return self.threshold
