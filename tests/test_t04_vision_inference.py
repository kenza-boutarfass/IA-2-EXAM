"""Tests unitaires et bout-en-bout — Tâche 04 : Validation F1, Vie privée C12, Top-3 F2, Grad-CAM F3 et Doute OOD F4.

Règle stricte : aucun accès à `AHE-test`, `Fes-50` ni `OOD-20` dans cette suite de tests.
Tous les essais utilisent des images synthétiques en mémoire / `tmp_path` et un modèle PyTorch contrôlé.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.vision.data_pipeline import CANONICAL_8_CLASSES
from src.vision.gradcam import GradCAM
from src.vision.inference import (
    CLASS_LABELS_FR,
    ArchitecturalVisionPredictor,
    ImageUploadValidationError,
    validate_upload,
)
from src.vision.ood import EUROPEAN_BIAS_WARNING_FR, OODDetector, TemperatureScaler


class _ControllableDummyConvNet(nn.Module):
    """Petit CNN PyTorch déterministe exposant `target_conv_layer` avec logits pilotables pour tester F2/F3/F4."""

    def __init__(self, num_classes: int = 8, sharp_class: int | None = 0) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, num_classes)
        self.sharp_class = sharp_class
        self._init_params()

    def _init_params(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_normal_(self.conv.weight)
            nn.init.zeros_(self.conv.bias)
            if self.sharp_class is None:
                # Poids nuls -> logits tous égaux à 0 -> distribution uniforme (entropie maximale = doute OOD F4)
                nn.init.zeros_(self.fc.weight)
                nn.init.zeros_(self.fc.bias)
            else:
                nn.init.zeros_(self.fc.weight)
                nn.init.constant_(self.fc.bias, -3.0)
                self.fc.bias[self.sharp_class] = 6.0
                self.fc.weight[self.sharp_class, 0] = 1.5

    @property
    def target_conv_layer(self) -> nn.Module:
        return self.conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.relu(self.conv(x))
        pooled = self.pool(feat).flatten(1)
        return self.fc(pooled)


def _create_rgb_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (300, 220), with_exif: bool = False) -> bytes:
    """Crée une image synthétique encodée en mémoire avec ou sans métadonnées EXIF."""
    rng = np.random.default_rng(123)
    arr = rng.integers(20, 235, size=(size[1], size[0], 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    if with_exif:
        exif = pil_img.getexif()
        exif[0x010E] = "GPS_FAKE_COORDINATES_FES"
        pil_img.save(buf, format=fmt, exif=exif.tobytes())
    else:
        pil_img.save(buf, format=fmt)
    return buf.getvalue()


def test_f1_validate_upload_accepts_valid_jpg_and_png(tmp_path: Path) -> None:
    """Vérifie F1 : les vrais fichiers JPG et PNG <= 10 Mo sont acceptés."""
    jpg_path = tmp_path / "colonne.jpg"
    png_path = tmp_path / "voute.png"
    jpg_path.write_bytes(_create_rgb_image_bytes("JPEG"))
    png_path.write_bytes(_create_rgb_image_bytes("PNG"))

    img_jpg = validate_upload(jpg_path)
    img_png = validate_upload(png_path)
    assert img_jpg.size == (300, 220)
    assert img_png.size == (300, 220)


def test_f1_validate_upload_rejects_oversized_wrong_extension_spoofed_and_corrupted(tmp_path: Path) -> None:
    """Vérifie F1 : rejet explicite en français si > 10 Mo, mauvaise extension, BMP déguisé en .jpg ou fichier corrompu."""
    # 1) Extension interdite (.pdf / .gif)
    bad_ext = tmp_path / "document.pdf"
    bad_ext.write_bytes(b"%PDF-1.4 fake")
    with pytest.raises(ImageUploadValidationError, match="JPG ou PNG"):
        validate_upload(bad_ext)

    # 2) Fichier > 10 Mo
    oversized = tmp_path / "huge.jpg"
    oversized.write_bytes(b"\xff\xd8\xff" + b"0" * (10 * 1024 * 1024 + 512))
    with pytest.raises(ImageUploadValidationError, match="10 Mo"):
        validate_upload(oversized)

    # 3) Magic bytes falsifiés : vrai fichier BMP renommé en .jpg
    bmp_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 40, 40)).save(bmp_buf, format="BMP")
    spoofed_jpg = tmp_path / "spoofed.jpg"
    spoofed_jpg.write_bytes(bmp_buf.getvalue())
    with pytest.raises(ImageUploadValidationError, match="Signature binaire non supportée"):
        validate_upload(spoofed_jpg)

    # 4) Octets corrompus avec extension .png
    corrupted = tmp_path / "broken.png"
    corrupted.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted_payload_xyz")
    with pytest.raises(ImageUploadValidationError, match="invalide ou corrompu"):
        validate_upload(corrupted)


def test_f3_gradcam_hooks_overlay_dimensions_and_cleanup() -> None:
    """Vérifie F3 : Grad-CAM produit une carte [0, 1] à la taille originale, superpose JET et nettoie ses hooks."""
    model = _ControllableDummyConvNet(num_classes=8, sharp_class=1)
    conv_layer = model.target_conv_layer
    hooks_before = len(conv_layer._forward_hooks) + len(conv_layer._backward_hooks)

    base_img = Image.open(io.BytesIO(_create_rgb_image_bytes("PNG", size=(340, 210)))).convert("RGB")
    x = torch.randn(1, 3, 224, 224)

    cam = GradCAM(model)
    assert len(conv_layer._forward_hooks) + len(conv_layer._backward_hooks) == hooks_before + 2

    out = cam.generate(input_tensor=x, base_pil_image=base_img, target_class_idx=1)
    assert out.target_class_idx == 1
    assert out.heatmap_normalized.shape == (210, 340)
    assert 0.0 <= float(out.heatmap_normalized.min()) <= float(out.heatmap_normalized.max()) <= 1.0
    assert out.overlay_image.size == (340, 210)
    assert not np.array_equal(np.asarray(out.overlay_image), np.asarray(base_img))

    cam.remove()
    assert len(conv_layer._forward_hooks) + len(conv_layer._backward_hooks) == hooks_before
    with pytest.raises(RuntimeError, match="supprimés"):
        cam.generate(input_tensor=x, base_pil_image=base_img)


def test_f4_temperature_scaler_and_ood_detector_forbid_test_split_leakage() -> None:
    """Vérifie F4 & Règle d'or : calibration autorisée sur split='val', bloquée immédiatement sur split='test'."""
    model = _ControllableDummyConvNet(num_classes=8, sharp_class=0)

    class _TaggedDataset(TensorDataset):
        def __init__(self, split: str, manifest_csv: str = "data/ahe/ahe_8classes_splits.csv") -> None:
            super().__init__(torch.randn(12, 3, 64, 64), torch.zeros(12, dtype=torch.long))
            self.split = split
            self.manifest_csv = manifest_csv

    val_loader = DataLoader(_TaggedDataset(split="val"), batch_size=6)
    test_loader = DataLoader(_TaggedDataset(split="test"), batch_size=6)
    fes_loader = DataLoader(_TaggedDataset(split="val", manifest_csv="data/fes_photos/fes_50_manifest.csv"), batch_size=6)

    scaler = TemperatureScaler()
    temp = scaler.fit_on_val(model, val_loader)
    assert temp > 0.0

    detector = OODDetector()
    thresh = detector.fit_on_val(model, val_loader, scaler=scaler, target_id_recall=0.90)
    assert 0.15 <= thresh <= 0.95

    with pytest.raises(ValueError, match="Interdiction méthodologique"):
        scaler.fit_on_val(model, test_loader)
    with pytest.raises(ValueError, match="Interdiction méthodologique"):
        detector.fit_on_val(model, test_loader)
    with pytest.raises(ValueError, match="Interdiction méthodologique"):
        detector.fit_on_val(model, fes_loader)


def test_end_to_end_inference_confident_vs_uncertain_ood_and_c12_privacy(tmp_path: Path) -> None:
    """Vérifie de bout en bout F1 + C12 + F2 + F3 + F4 pour un cas reconnu (Colonne) et un cas hors-classe (OOD)."""
    img_path = tmp_path / "photo_touriste.jpg"
    img_path.write_bytes(_create_rgb_image_bytes("JPEG", size=(280, 200), with_exif=True))

    # Cas 1 : Modèle très confiant sur la classe 0 ('colonne')
    confident_model = _ControllableDummyConvNet(num_classes=8, sharp_class=0)
    predictor_ok = ArchitecturalVisionPredictor(
        model=confident_model,
        classes=CANONICAL_8_CLASSES,
        ood_threshold=0.60,
    )
    res_ok = predictor_ok.predict(img_path)

    assert res_ok.is_uncertain is False
    assert res_ok.predicted_class == "colonne"
    assert res_ok.predicted_label_fr == CLASS_LABELS_FR["colonne"]
    assert res_ok.warning_message is None
    assert len(res_ok.top3) == 3
    assert res_ok.top3[0].probability >= res_ok.top3[1].probability >= res_ok.top3[2].probability
    assert res_ok.exif_stripped is True
    assert len(res_ok.sanitized_image.getexif()) == 0
    assert res_ok.gradcam_overlay.size == (280, 200)

    # Cas 2 : Modèle face à un motif inconnu (zellige/mouqarnas -> distribution plate, entropie maximale)
    uncertain_model = _ControllableDummyConvNet(num_classes=8, sharp_class=None)
    predictor_ood = ArchitecturalVisionPredictor(
        model=uncertain_model,
        classes=CANONICAL_8_CLASSES,
        ood_threshold=0.55,
    )
    res_ood = predictor_ood.predict(img_path)

    assert res_ood.is_uncertain is True
    assert res_ood.predicted_class is None, "F4 : aucune classe connue ne doit être forcée en cas de doute !"
    assert res_ood.predicted_label_fr is None
    assert res_ood.warning_message == EUROPEAN_BIAS_WARNING_FR
    assert "patrimoine européen" in (res_ood.warning_message or "")

    agent_payload = res_ood.to_agent_dict()
    assert agent_payload["status"] == "uncertain_ood"
    assert agent_payload["predicted_class"] is None
    assert len(agent_payload["top3_classes"]) == 3  # type: ignore[arg-type]
