"""Boucle d'entraînement, sélection sur validation et sérialisation des checkpoints PyTorch (C2, C3, C9).

Règle méthodologique absolue (Cahier des charges p. 5) :
- Le jeu de test n'est JAMAIS passé à ce module d'entraînement.
- La sélection du meilleur checkpoint, le early-stopping et tout réglage se font EXCLUSIVEMENT
  sur `val_loader` via le F1-macro.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.vision.data_pipeline import CANONICAL_8_CLASSES
from src.vision.models import build_vision_model, count_parameters


@dataclass
class EpochMetrics:
    """Métriques enregistrées à la fin d'une époque sur `train` et `val`."""

    epoch: int
    train_loss: float
    train_acc: float
    train_f1_macro: float
    val_loss: float
    val_acc: float
    val_f1_macro: float
    lr: float
    elapsed_sec: float


@dataclass
class TrainingSummary:
    """Résumé complet d'une session d'entraînement reproductible (C2, C3)."""

    model_kind: str
    classes: List[str]
    seed: int
    device: str
    total_params: int
    trainable_params: int
    epochs_ran: int
    best_epoch: int
    best_val_f1_macro: float
    best_val_acc: float
    total_training_time_sec: float
    checkpoint_path: str
    history: List[EpochMetrics] = field(default_factory=list)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[Tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, object]:
    """Évalue un modèle en mode `eval()` sans mise à jour des poids ni calcul de gradient."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(inputs)
        loss = criterion(logits, targets)

        batch_sz = targets.size(0)
        total_loss += float(loss.item()) * batch_sz
        total_samples += batch_sz

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(all_targets, all_preds)) if all_targets else 0.0
    f1_macro = float(f1_score(all_targets, all_preds, average="macro", zero_division=0)) if all_targets else 0.0

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "f1_macro": f1_macro,
        "y_true": all_targets,
        "y_pred": all_preds,
    }


def train_vision_classifier(
    *,
    model: nn.Module,
    model_kind: str,
    train_loader: DataLoader[Tuple[torch.Tensor, int]],
    val_loader: DataLoader[Tuple[torch.Tensor, int]],
    checkpoint_path: Path,
    epochs: int = 15,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
    patience: int = 5,
    use_amp: bool = True,
    seed: int = 42,
    classes: Sequence[str] = CANONICAL_8_CLASSES,
    device: Optional[torch.device] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> TrainingSummary:
    """Entraîne un modèle PyTorch et sauvegarde uniquement le checkpoint maximisant `val_f1_macro`."""
    if train_loader is val_loader:
        raise ValueError("train_loader et val_loader doivent être distincts.")

    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(resolved_device)

    param_counts = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if optimizer is None:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=learning_rate * 0.01
    )

    amp_enabled = bool(use_amp and resolved_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history: List[EpochMetrics] = []

    t_start_total = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_epoch = time.perf_counter()
        model.train()

        running_loss = 0.0
        seen = 0
        train_preds: List[int] = []
        train_targets: List[int] = []

        for inputs, targets in train_loader:
            inputs = inputs.to(resolved_device, non_blocking=True)
            targets = targets.to(resolved_device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=resolved_device.type, enabled=amp_enabled):
                logits = model(inputs)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            bsz = targets.size(0)
            running_loss += float(loss.item()) * bsz
            seen += bsz
            train_preds.extend(torch.argmax(logits.detach(), dim=1).cpu().tolist())
            train_targets.extend(targets.cpu().tolist())

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(1, seen)
        train_acc = float(accuracy_score(train_targets, train_preds)) if train_targets else 0.0
        train_f1 = float(f1_score(train_targets, train_preds, average="macro", zero_division=0)) if train_targets else 0.0

        val_res = evaluate_loader(model, val_loader, criterion, resolved_device)
        val_loss = float(val_res["loss"])
        val_acc = float(val_res["accuracy"])
        val_f1 = float(val_res["f1_macro"])
        elapsed_ep = time.perf_counter() - t_epoch

        history.append(
            EpochMetrics(
                epoch=epoch,
                train_loss=round(train_loss, 5),
                train_acc=round(train_acc, 5),
                train_f1_macro=round(train_f1, 5),
                val_loss=round(val_loss, 5),
                val_acc=round(val_acc, 5),
                val_f1_macro=round(val_f1, 5),
                lr=current_lr,
                elapsed_sec=round(elapsed_ep, 2),
            )
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if patience > 0 and epochs_without_improvement >= patience:
            break

    total_time = round(time.perf_counter() - t_start_total, 2)
    model.load_state_dict(best_state_dict)

    summary = TrainingSummary(
        model_kind=model_kind,
        classes=list(classes),
        seed=seed,
        device=str(resolved_device),
        total_params=param_counts["total"],
        trainable_params=param_counts["trainable"],
        epochs_ran=len(history),
        best_epoch=best_epoch,
        best_val_f1_macro=round(best_val_f1, 5),
        best_val_acc=round(best_val_acc, 5),
        total_training_time_sec=total_time,
        checkpoint_path=str(checkpoint_path),
        history=history,
    )

    save_vision_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        model_kind=model_kind,
        classes=classes,
        summary=summary,
    )
    return summary


def save_vision_checkpoint(
    *,
    checkpoint_path: Path,
    model: nn.Module,
    model_kind: str,
    classes: Sequence[str] = CANONICAL_8_CLASSES,
    summary: Optional[TrainingSummary] = None,
    calibrated_threshold: Optional[float] = None,
    temperature: float = 1.0,
) -> None:
    """Sauvegarde un checkpoint auto-descriptif (poids + métadonnées + calibration OOD)."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "model_kind": model_kind,
        "classes": list(classes),
        "num_classes": len(classes),
        "state_dict": model.state_dict(),
        "temperature": float(temperature),
        "calibrated_threshold": calibrated_threshold,
        "training_summary": asdict(summary) if summary is not None else None,
    }
    torch.save(payload, checkpoint_path)


def load_vision_checkpoint(
    checkpoint_path: Path | str,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Recharge un modèle PyTorch FèsGuide et ses métadonnées depuis un fichier `.pt`."""
    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint modèle introuvable : {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=resolved_device, weights_only=False)
    model_kind = str(payload["model_kind"])
    classes = list(payload.get("classes", CANONICAL_8_CLASSES))

    # `pretrained=False` évite tout téléchargement réseau lors du rechargement de nos propres poids
    model = build_vision_model(model_kind=model_kind, num_classes=len(classes), pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.to(resolved_device)
    model.eval()
    return model, payload
