"""Tests unitaires et d'intégration — Tâche 05 : Évaluation Vision figée, calibration val, OOD et export erreurs Grad-CAM.

Règle stricte : aucun accès aux vrais jeux `AHE-test`, `Fes-50` ni `OOD-20` dans cette suite unitaire.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.core.config import PROJECT_ROOT
from src.vision.data_pipeline import CANONICAL_8_CLASSES
from src.vision.evaluation import (
    calibrate_model_on_val,
    evaluate_manifest_classification,
    evaluate_ood_manifest,
    render_vision_comparison_markdown,
)
from src.vision.ood import OODDetector, TemperatureScaler


class _ColorCodedDummyNet(nn.Module):
    """CNN synthétique prédictible qui reconnaît la teinte moyenne pour tester précisément les métriques F1/CM/OOD."""

    def __init__(self, num_classes: int = 8, force_uncertain: bool = False) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.fc = nn.Linear(8, num_classes)
        self.force_uncertain = force_uncertain

    @property
    def target_conv_layer(self) -> nn.Module:
        return self.conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.relu(self.conv(x))
        pooled = feat.mean(dim=(2, 3))
        if self.force_uncertain:
            # Distribution quasi uniforme -> doute OOD déclenché
            return self.fc(pooled) * 0.0
        # Utilise la moyenne du canal R normalisé pour séparer la classe 0 (R>0) de la classe 1 (R<=0)
        r_mean = x[:, 0].mean(dim=(1, 2))
        logits = torch.full((x.size(0), 8), -4.0, device=x.device)
        logits[:, 0] = torch.where(r_mean > 0.0, 5.0, -4.0)
        logits[:, 1] = torch.where(r_mean <= 0.0, 5.0, -4.0)
        # Ajoute une petite contribution différentiable de `pooled` pour permettre Grad-CAM backward()
        return logits + 1e-3 * self.fc(pooled)


def _save_solid_image(path: Path, rgb: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((128, 128, 3), rgb, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def test_evaluate_manifest_classification_computes_metrics_and_exports_gradcam_errors(tmp_path: Path) -> None:
    """Vérifie F1 macro, matrice de confusion et génération des figures d'erreurs Grad-CAM."""
    img_root = tmp_path / "imgs"
    # Rouge vif -> canal R normalisé > 0 -> prédit classe 0 ('colonne')
    # Bleu foncé -> canal R normalisé < 0 -> prédit classe 1 ('voute')
    _save_solid_image(img_root / "colonne/c1.png", (240, 20, 20))  # vrai=colonne, pred=colonne (OK)
    _save_solid_image(img_root / "voute/v1.png", (20, 20, 240))    # vrai=voute, pred=voute (OK)
    _save_solid_image(img_root / "voute/v_err.png", (240, 20, 20)) # vrai=voute, pred=colonne (ERREUR)

    manifest = tmp_path / "test_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["relative_path", "label", "split"])
        w.writeheader()
        w.writerow({"relative_path": "colonne/c1.png", "label": "colonne", "split": "test"})
        w.writerow({"relative_path": "voute/v1.png", "label": "voute", "split": "test"})
        w.writerow({"relative_path": "voute/v_err.png", "label": "voute", "split": "test"})
        w.writerow({"relative_path": "colonne/c1.png", "label": "colonne", "split": "train"})  # doit être ignoré

    model = _ColorCodedDummyNet(num_classes=8, force_uncertain=False)
    fig_dir = tmp_path / "figures"

    report, errors = evaluate_manifest_classification(
        model=model,
        manifest_csv=manifest,
        images_root=img_root,
        dataset_name="ahe_test",
        path_column="relative_path",
        label_column="label",
        split_filter="test",
        scaler=TemperatureScaler(1.0),
        ood_detector=OODDetector(threshold=0.50),
        classes=CANONICAL_8_CLASSES,
        error_figures_dir=fig_dir,
        max_error_figures=2,
    )

    assert report.num_samples == 3
    assert report.accuracy == pytest.approx(2 / 3, abs=1e-3)
    assert report.errors_count == 1
    assert len(errors) == 1
    assert errors[0].true_label == "voute"
    assert errors[0].top1_class == "colonne"
    assert errors[0].gradcam_figure_path is not None
    assert Path(errors[0].gradcam_figure_path).exists()


def test_evaluate_ood_manifest_counts_flagged_and_missed_cases(tmp_path: Path) -> None:
    """Vérifie le comptage OOD par catégorie (zellige, mouqarnas, minaret) et l'export des cas ratés."""
    img_root = tmp_path / "ood_imgs"
    _save_solid_image(img_root / "zellige/z1.png", (180, 120, 40))
    _save_solid_image(img_root / "mouqarnas/m1.png", (120, 140, 160))

    ood_csv = tmp_path / "ood_manifest.csv"
    with ood_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "label", "local_filename"])
        w.writeheader()
        w.writerow({"image_id": "ood_001", "label": "zellige", "local_filename": "zellige/z1.png"})
        w.writerow({"image_id": "ood_002", "label": "mouqarnas", "local_filename": "mouqarnas/m1.png"})

    # 1) Modèle incertain -> 2/2 signalés comme douteux (taux = 1.0)
    uncertain_model = _ColorCodedDummyNet(num_classes=8, force_uncertain=True)
    rep_ok, missed_ok = evaluate_ood_manifest(
        model=uncertain_model,
        ood_manifest_csv=ood_csv,
        images_root=img_root,
        scaler=TemperatureScaler(1.0),
        ood_detector=OODDetector(threshold=0.50),
    )
    assert rep_ok.flagged_uncertain_count == 2
    assert rep_ok.detection_rate == 1.0
    assert missed_ok == []
    assert rep_ok.by_category["zellige"]["flagged_uncertain"] == 1

    # 2) Modèle sur-confiant -> 0/2 signalés, 2 cas manqués avec planches Grad-CAM générées
    confident_model = _ColorCodedDummyNet(num_classes=8, force_uncertain=False)
    rep_miss, missed_list = evaluate_ood_manifest(
        model=confident_model,
        ood_manifest_csv=ood_csv,
        images_root=img_root,
        scaler=TemperatureScaler(1.0),
        ood_detector=OODDetector(threshold=0.50),
        error_figures_dir=tmp_path / "ood_errs",
        max_error_figures=2,
    )
    assert rep_miss.flagged_uncertain_count == 0
    assert len(missed_list) == 2
    assert all(m.error_type == "ood_missed_forced_class" for m in missed_list)
    assert all(m.gradcam_figure_path and Path(m.gradcam_figure_path).exists() for m in missed_list)


def test_calibrate_on_val_and_markdown_table_rendering() -> None:
    """Vérifie la calibration sur val et le formatage du tableau comparatif Markdown C3."""
    class _ValOnlyDS(TensorDataset):
        def __init__(self) -> None:
            super().__init__(torch.randn(10, 3, 64, 64), torch.zeros(10, dtype=torch.long))
            self.split = "val"

    val_loader = DataLoader(_ValOnlyDS(), batch_size=5)
    model = _ColorCodedDummyNet(num_classes=8, force_uncertain=False)
    scaler, detector = calibrate_model_on_val(model, val_loader, target_id_recall=0.90)
    assert scaler.temperature > 0.0
    assert 0.15 <= detector.threshold <= 0.95

    mock_payload = {
        "cnn_scratch": {
            "model_kind": "cnn_scratch",
            "ahe_test": {"f1_macro": 0.7421, "accuracy": 0.7510},
            "fes_50": {"f1_macro": 0.5200, "accuracy": 0.5400},
            "ood_20": {"flagged_uncertain_count": 15, "num_samples": 20, "detection_rate": 0.75},
        },
        "pretrained": {
            "model_kind": "resnet50",
            "ahe_test": {"f1_macro": 0.9120, "accuracy": 0.9180},
            "fes_50": {"f1_macro": 0.6800, "accuracy": 0.7000},
            "ood_20": {"flagged_uncertain_count": 17, "num_samples": 20, "detection_rate": 0.85},
        },
    }
    md = render_vision_comparison_markdown(mock_payload)
    assert "CNN from scratch" in md
    assert "resnet50" in md
    assert "17/20" in md
    assert "split='val'" in md


def test_evaluation_colab_notebook_is_valid_ipynb() -> None:
    """Vérifie que le notebook d'évaluation Colab est un JSON nbformat 4 valide."""
    nb_path = PROJECT_ROOT / "notebooks" / "02_vision_evaluation_colab.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 4
