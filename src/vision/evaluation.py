"""Évaluation finale figée du module Vision (Tâche 05 — C3, L2, L4, Analyse d'erreurs).

Protocole méthodologique strict (Cahier des charges p. 5) :
1. La calibration post-hoc (`TemperatureScaler` + seuil `OODDetector`) s'effectue UNIQUEMENT
   sur `val_loader` (`split == 'val'`).
2. L'évaluation sur `AHE-test`, `Fes-50` et `OOD-20` s'exécute en passe unique figée
   (`model.eval()`, zéro ajustement d'hyperparamètre ni de seuil après observation du test).
3. Extraction automatique des cas d'erreurs (AHE-test, Fes-50, OOD-20) avec génération de
   planches Grad-CAM (`F3`) prêtes pour le rapport de 15 à 20 pages.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.vision.data_pipeline import CANONICAL_8_CLASSES
from src.vision.datasets import build_class_mappings, build_transforms
from src.vision.gradcam import GradCAM
from src.vision.inference import CLASS_LABELS_FR
from src.vision.ood import OODDetector, TemperatureScaler
from src.vision.trainer import load_vision_checkpoint, save_vision_checkpoint


@dataclass
class VisionErrorCase:
    """Cas d'erreur réel extrait pour l'analyse du rapport (p. 5 : >= 10 erreurs au total)."""

    dataset: str  # "ahe_test", "fes_50", "ood_20"
    image_id: str
    image_rel_path: str
    true_label: str
    predicted_label: Optional[str]
    top1_class: str
    top1_prob: float
    combined_ood_score: float
    ood_threshold: float
    is_uncertain: bool
    error_type: str  # "misclassification" ou "ood_missed_forced_class"
    gradcam_figure_path: Optional[str] = None


@dataclass
class ClassificationEvalReport:
    """Métriques complètes sur un jeu étiqueté (`AHE-test` ou `Fes-50`)."""

    dataset_name: str
    num_samples: int
    classes_evaluated: List[str]
    accuracy: float
    f1_macro: float
    f1_weighted: float
    per_class_f1: Dict[str, float]
    confusion_matrix: List[List[int]]
    uncertain_rate: float
    errors_count: int


@dataclass
class OODEvalReport:
    """Métriques complètes sur le jeu hors-classes (`OOD-20`, objectif >= 14 / 20)."""

    dataset_name: str
    num_samples: int
    flagged_uncertain_count: int
    detection_rate: float
    threshold_used: float
    temperature_used: float
    by_category: Dict[str, Dict[str, object]]
    mean_combined_score: float
    missed_cases_count: int


def calibrate_model_on_val(
    model: nn.Module,
    val_loader: DataLoader[Tuple[torch.Tensor, int]],
    target_id_recall: float = 0.90,
    device: Optional[torch.device] = None,
) -> Tuple[TemperatureScaler, OODDetector]:
    """Calibre la température et le seuil OOD EXCLUSIVEMENT sur `val_loader` (`split == 'val'`)."""
    scaler = TemperatureScaler()
    scaler.fit_on_val(model, val_loader, device=device)

    detector = OODDetector()
    detector.fit_on_val(
        model,
        val_loader,
        scaler=scaler,
        target_id_recall=target_id_recall,
        device=device,
    )
    return scaler, detector


def _predict_single_pil(
    model: nn.Module,
    pil_img: Image.Image,
    transform: object,
    scaler: TemperatureScaler,
    ood_detector: OODDetector,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int, float, object]:
    """Passe forward unique sans gradient + évaluation OOD sur une image PIL."""
    rgb = pil_img.convert("RGB")
    tensor = transform(rgb).unsqueeze(0).to(device)  # type: ignore[operator]
    with torch.no_grad():
        logits = model(tensor)
        probs = scaler.scaled_probabilities(logits).squeeze(0).cpu()
    top1_idx = int(torch.argmax(probs).item())
    top1_prob = float(probs[top1_idx].item())
    ood_res = ood_detector.assess_probabilities(probs)
    return tensor, probs, top1_idx, top1_prob, ood_res


def evaluate_manifest_classification(
    *,
    model: nn.Module,
    manifest_csv: Path,
    images_root: Path,
    dataset_name: str,
    path_column: str,
    label_column: str,
    scaler: TemperatureScaler,
    ood_detector: OODDetector,
    classes: Sequence[str] = CANONICAL_8_CLASSES,
    split_filter: Optional[str] = None,
    image_size: int = 224,
    device: Optional[torch.device] = None,
    error_figures_dir: Optional[Path] = None,
    max_error_figures: int = 4,
) -> Tuple[ClassificationEvalReport, List[VisionErrorCase]]:
    """Évalue un modèle figé sur un manifeste CSV (`AHE-test` ou `Fes-50`) et exporte les erreurs Grad-CAM."""
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifeste introuvable : {manifest_csv}")

    resolved_device = device or next(model.parameters()).device
    model.eval()
    transform = build_transforms(image_size=image_size, is_train=False)
    class_to_idx, idx_to_class = build_class_mappings(classes)

    y_true: List[int] = []
    y_pred: List[int] = []
    uncertain_count = 0
    error_cases: List[VisionErrorCase] = []
    saved_figures = 0

    if error_figures_dir is not None:
        error_figures_dir.mkdir(parents=True, exist_ok=True)

    with manifest_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    filtered_rows = [
        r for r in rows if (split_filter is None or r.get("split") == split_filter)
    ]
    if not filtered_rows:
        raise ValueError(f"Aucune ligne trouvée dans {manifest_csv} (split_filter={split_filter!r}).")

    for idx_row, row in enumerate(filtered_rows):
        true_label = row[label_column]
        if true_label not in class_to_idx:
            continue
        rel_path = row[path_column]
        img_path = images_root / rel_path
        if not img_path.exists():
            raise FileNotFoundError(f"Image de test introuvable : {img_path}")

        with Image.open(img_path) as pil_img:
            rgb_img = pil_img.convert("RGB")
            input_tensor, _probs, top1_idx, top1_prob, ood_res = _predict_single_pil(
                model=model,
                pil_img=rgb_img,
                transform=transform,
                scaler=scaler,
                ood_detector=ood_detector,
                device=resolved_device,
            )

            true_idx = class_to_idx[true_label]
            top1_class = idx_to_class[top1_idx]
            y_true.append(true_idx)
            y_pred.append(top1_idx)

            if ood_res.is_uncertain:
                uncertain_count += 1

            if top1_idx != true_idx:
                fig_path_str: Optional[str] = None
                if error_figures_dir is not None and saved_figures < max_error_figures:
                    with GradCAM(model) as cam_engine:
                        cam_out = cam_engine.generate(
                            input_tensor=input_tensor,
                            base_pil_image=rgb_img,
                            target_class_idx=top1_idx,
                        )
                    img_id = row.get("image_id") or f"{dataset_name}_{idx_row:04d}"
                    fig_file = error_figures_dir / f"{dataset_name}_err_{saved_figures + 1}_{img_id}_true-{true_label}_pred-{top1_class}.png"
                    cam_out.overlay_image.save(fig_file)
                    fig_path_str = fig_file.as_posix()
                    saved_figures += 1

                error_cases.append(
                    VisionErrorCase(
                        dataset=dataset_name,
                        image_id=row.get("image_id") or f"{dataset_name}_{idx_row:04d}",
                        image_rel_path=rel_path,
                        true_label=true_label,
                        predicted_label=None if ood_res.is_uncertain else top1_class,
                        top1_class=top1_class,
                        top1_prob=round(top1_prob, 4),
                        combined_ood_score=round(float(ood_res.combined_score), 4),
                        ood_threshold=round(float(ood_res.threshold), 4),
                        is_uncertain=bool(ood_res.is_uncertain),
                        error_type="misclassification",
                        gradcam_figure_path=fig_path_str,
                    )
                )

    present_indices = sorted(set(y_true))
    present_names = [idx_to_class[i] for i in present_indices]

    acc = float(accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, labels=present_indices, average="macro", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, labels=present_indices, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=present_indices).tolist()

    cls_rep = classification_report(
        y_true,
        y_pred,
        labels=present_indices,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )
    per_class_f1 = {
        name: round(float(cls_rep[name]["f1-score"]), 4) for name in present_names
    }

    report = ClassificationEvalReport(
        dataset_name=dataset_name,
        num_samples=len(y_true),
        classes_evaluated=present_names,
        accuracy=round(acc, 4),
        f1_macro=round(f1_mac, 4),
        f1_weighted=round(f1_w, 4),
        per_class_f1=per_class_f1,
        confusion_matrix=cm,
        uncertain_rate=round(uncertain_count / max(1, len(y_true)), 4),
        errors_count=len(error_cases),
    )
    return report, error_cases


def evaluate_ood_manifest(
    *,
    model: nn.Module,
    ood_manifest_csv: Path,
    images_root: Path,
    scaler: TemperatureScaler,
    ood_detector: OODDetector,
    classes: Sequence[str] = CANONICAL_8_CLASSES,
    image_size: int = 224,
    device: Optional[torch.device] = None,
    error_figures_dir: Optional[Path] = None,
    max_error_figures: int = 3,
) -> Tuple[OODEvalReport, List[VisionErrorCase]]:
    """Évalue le signalement de doute sur `OOD-20` (zellige, mouqarnas, minaret — objectif >= 14 / 20)."""
    if not ood_manifest_csv.exists():
        raise FileNotFoundError(f"Manifeste OOD introuvable : {ood_manifest_csv}")

    resolved_device = device or next(model.parameters()).device
    model.eval()
    transform = build_transforms(image_size=image_size, is_train=False)
    _, idx_to_class = build_class_mappings(classes)

    with ood_manifest_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Manifeste OOD vide : {ood_manifest_csv}")

    if error_figures_dir is not None:
        error_figures_dir.mkdir(parents=True, exist_ok=True)

    flagged_total = 0
    combined_scores: List[float] = []
    by_category: Dict[str, Dict[str, int]] = {}
    missed_cases: List[VisionErrorCase] = []
    saved_figures = 0

    for row in rows:
        category = row["label"]
        rel_path = row["local_filename"]
        img_id = row.get("image_id", rel_path)
        img_path = images_root / rel_path
        if not img_path.exists():
            raise FileNotFoundError(f"Image OOD introuvable : {img_path}")

        cat_stats = by_category.setdefault(category, {"total": 0, "flagged_uncertain": 0})
        cat_stats["total"] += 1

        with Image.open(img_path) as pil_img:
            rgb_img = pil_img.convert("RGB")
            input_tensor, _probs, top1_idx, top1_prob, ood_res = _predict_single_pil(
                model=model,
                pil_img=rgb_img,
                transform=transform,
                scaler=scaler,
                ood_detector=ood_detector,
                device=resolved_device,
            )

            combined_scores.append(float(ood_res.combined_score))
            if ood_res.is_uncertain:
                flagged_total += 1
                cat_stats["flagged_uncertain"] += 1
            else:
                top1_class = idx_to_class[top1_idx]
                fig_path_str: Optional[str] = None
                if error_figures_dir is not None and saved_figures < max_error_figures:
                    with GradCAM(model) as cam_engine:
                        cam_out = cam_engine.generate(
                            input_tensor=input_tensor,
                            base_pil_image=rgb_img,
                            target_class_idx=top1_idx,
                        )
                    fig_file = error_figures_dir / f"ood_20_missed_{saved_figures + 1}_{img_id}_true-{category}_forced-{top1_class}.png"
                    cam_out.overlay_image.save(fig_file)
                    fig_path_str = fig_file.as_posix()
                    saved_figures += 1

                missed_cases.append(
                    VisionErrorCase(
                        dataset="ood_20",
                        image_id=img_id,
                        image_rel_path=rel_path,
                        true_label=category,
                        predicted_label=top1_class,
                        top1_class=top1_class,
                        top1_prob=round(top1_prob, 4),
                        combined_ood_score=round(float(ood_res.combined_score), 4),
                        ood_threshold=round(float(ood_res.threshold), 4),
                        is_uncertain=False,
                        error_type="ood_missed_forced_class",
                        gradcam_figure_path=fig_path_str,
                    )
                )

    formatted_by_cat: Dict[str, Dict[str, object]] = {}
    for cat, counts in by_category.items():
        rate = counts["flagged_uncertain"] / max(1, counts["total"])
        formatted_by_cat[cat] = {
            "total": counts["total"],
            "flagged_uncertain": counts["flagged_uncertain"],
            "detection_rate": round(rate, 4),
        }

    report = OODEvalReport(
        dataset_name="ood_20",
        num_samples=len(rows),
        flagged_uncertain_count=flagged_total,
        detection_rate=round(flagged_total / max(1, len(rows)), 4),
        threshold_used=round(float(ood_detector.threshold), 5),
        temperature_used=round(float(scaler.temperature), 5),
        by_category=formatted_by_cat,
        mean_combined_score=round(float(np.mean(combined_scores)), 4),
        missed_cases_count=len(missed_cases),
    )
    return report, missed_cases


def render_vision_comparison_markdown(metrics_payload: Dict[str, object]) -> str:
    """Génère le tableau comparatif Markdown officiel (C3 & Section 5 du cahier des charges)."""
    cnn = metrics_payload["cnn_scratch"]  # type: ignore[index]
    pre = metrics_payload["pretrained"]  # type: ignore[index]

    cnn_ahe = cnn["ahe_test"]  # type: ignore[index]
    pre_ahe = pre["ahe_test"]  # type: ignore[index]
    cnn_fes = cnn["fes_50"]  # type: ignore[index]
    pre_fes = pre["fes_50"]  # type: ignore[index]
    cnn_ood = cnn["ood_20"]  # type: ignore[index]
    pre_ood = pre["ood_20"]  # type: ignore[index]

    gap_cnn = round(float(cnn_ahe["f1_macro"]) - float(cnn_fes["f1_macro"]), 4)
    gap_pre = round(float(pre_ahe["f1_macro"]) - float(pre_fes["f1_macro"]), 4)

    lines = [
        "# Évaluation comparative Vision — FèsGuide (C3 & Section 5)",
        "",
        "| Modèle PyTorch | F1 macro AHE-test (8 cl.) | Objectif AHE | F1 macro Fès-50 (4 cl.) | Écart Europe -> Fès (ΔF1) | Doute OOD-20 (seuil `val`) | Objectif OOD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **CNN from scratch** | `{cnn_ahe['f1_macro']:.4f}` (Acc `{cnn_ahe['accuracy']:.4f}`) | ≥ 0,70 | "
            f"`{cnn_fes['f1_macro']:.4f}` (Acc `{cnn_fes['accuracy']:.4f}`) | `{gap_cnn:+.4f}` | "
            f"`{cnn_ood['flagged_uncertain_count']}/{cnn_ood['num_samples']}` ({cnn_ood['detection_rate']*100:.1f}%) | ≥ 14/20 |"
        ),
        (
            f"| **Modèle pré-entraîné ({pre['model_kind']})** | `{pre_ahe['f1_macro']:.4f}` (Acc `{pre_ahe['accuracy']:.4f}`) | ≥ 0,88 | "
            f"`{pre_fes['f1_macro']:.4f}` (Acc `{pre_fes['accuracy']:.4f}`) | `{gap_pre:+.4f}` | "
            f"`{pre_ood['flagged_uncertain_count']}/{pre_ood['num_samples']}` ({pre_ood['detection_rate']*100:.1f}%) | ≥ 14/20 |"
        ),
        "",
        "## Rappel méthodologique",
        "- Calibration (`TemperatureScaler` + seuil `OODDetector`) effectuée **exclusivement sur `split='val'`**.",
        "- Les jeux `AHE-test`, `Fes-50` et `OOD-20` ont été évalués en passe unique figée.",
        "- Les planches d'erreurs Grad-CAM exportées pour le rapport se trouvent dans `docs/figures/vision_errors/`.",
    ]
    return "\n".join(lines) + "\n"


def update_checkpoint_calibration(
    checkpoint_path: Path,
    temperature: float,
    calibrated_threshold: float,
    device: Optional[torch.device] = None,
) -> None:
    """Enregistre la température et le seuil calibrés sur `val` dans le checkpoint `.pt` existant."""
    model, payload = load_vision_checkpoint(checkpoint_path, device=device)
    save_vision_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        model_kind=str(payload["model_kind"]),
        classes=list(payload.get("classes", CANONICAL_8_CLASSES)),
        summary=None,
        calibrated_threshold=float(calibrated_threshold),
        temperature=float(temperature),
    )
    # Préserve `training_summary` d'origine s'il existait
    if payload.get("training_summary") is not None:
        updated = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        updated["training_summary"] = payload["training_summary"]
        torch.save(updated, checkpoint_path)
