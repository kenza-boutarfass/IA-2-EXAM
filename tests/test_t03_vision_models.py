"""Tests unitaires et d'intégration — Tâche 03 : Modèles PyTorch (CNN scratch & Pré-entraîné), Dataset & Trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.core.config import PROJECT_ROOT
from src.core.reproducibility import set_global_seed
from src.vision.data_pipeline import CANONICAL_8_CLASSES, export_split_manifest_csv, ImageRecord
from src.vision.datasets import AHEManifestDataset, create_seeded_dataloader
from src.vision.models import (
    HeritageCNNFromScratch,
    PretrainedHeritageClassifier,
    build_vision_model,
    count_parameters,
)
from src.vision.trainer import load_vision_checkpoint, train_vision_classifier


def _write_synthetic_split_dataset(base_dir: Path) -> tuple[Path, Path]:
    """Crée un mini-dataset synthétique de 8 classes avec manifeste C4 (train / val / test)."""
    img_root = base_dir / "images"
    records: list[ImageRecord] = []
    rng = np.random.default_rng(42)

    for cls_idx, cls_name in enumerate(CANONICAL_8_CLASSES):
        cdir = img_root / cls_name
        cdir.mkdir(parents=True, exist_ok=True)
        for item_idx, split_name in enumerate(["train", "train", "val", "test"]):
            arr = np.full((64, 64, 3), fill_value=(cls_idx * 28) % 255, dtype=np.uint8)
            noise = rng.integers(0, 25, size=(64, 64, 3), dtype=np.uint8)
            img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")
            rel = f"{cls_name}/sample_{item_idx}.png"
            img.save(img_root / rel)
            records.append(
                ImageRecord(
                    relative_path=rel,
                    label=cls_name,
                    sha256=f"sha_{cls_name}_{item_idx}",
                    dhash_hex=f"{cls_idx * 10 + item_idx:016x}",
                    monument_key=f"m_{cls_name}_{item_idx}",
                    group_id=f"grp_{cls_name}_{item_idx}",
                    split=split_name,
                )
            )

    manifest_csv = base_dir / "manifest.csv"
    export_split_manifest_csv(records, manifest_csv)
    return manifest_csv, img_root


def test_cnn_from_scratch_forward_backward_and_gradcam_hook_layer() -> None:
    """Vérifie l'architecture PyTorch du CNN from scratch (formes, gradients et couche cible Grad-CAM)."""
    set_global_seed(42)
    model = HeritageCNNFromScratch(num_classes=8, base_channels=16, dropout=0.2)
    params = count_parameters(model)
    assert params["total"] > 50_000
    assert params["trainable"] == params["total"]

    dummy = torch.randn(4, 3, 224, 224)
    captured_shapes: list[tuple[int, ...]] = []
    handle = model.target_conv_layer.register_forward_hook(
        lambda _m, _inp, out: captured_shapes.append(tuple(out.shape))
    )
    logits = model(dummy)
    handle.remove()

    assert logits.shape == (4, 8)
    assert len(captured_shapes) == 1
    assert captured_shapes[0][2:] == (7, 7)

    loss = logits.sum()
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)


def test_pretrained_classifier_freeze_unfreeze_and_param_groups() -> None:
    """Vérifie le contrôle de gel/dégel et les groupes de LR différentiels du modèle pré-entraîné (sans réseau)."""
    model = PretrainedHeritageClassifier(backbone_name="resnet18", num_classes=8, pretrained=False)

    model.set_backbone_trainable(False)
    frozen_counts = count_parameters(model)
    assert 0 < frozen_counts["trainable"] < frozen_counts["total"]

    model.set_backbone_trainable(True)
    unfrozen_counts = count_parameters(model)
    assert unfrozen_counts["trainable"] == unfrozen_counts["total"]

    groups = list(model.parameter_groups(backbone_lr=1e-4, head_lr=1e-3))
    assert len(groups) == 2
    assert groups[0]["lr"] == 1e-4
    assert groups[1]["lr"] == 1e-3

    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 8)


def test_manifest_dataset_strictly_isolates_splits(tmp_path: Path) -> None:
    """Vérifie que AHEManifestDataset n'expose jamais les images du split 'test' à 'train' ou 'val'."""
    manifest_csv, img_root = _write_synthetic_split_dataset(tmp_path)

    train_ds = AHEManifestDataset(manifest_csv, img_root, split="train", image_size=128)
    val_ds = AHEManifestDataset(manifest_csv, img_root, split="val", image_size=128)
    test_ds = AHEManifestDataset(manifest_csv, img_root, split="test", image_size=128)

    assert len(train_ds) == 16
    assert len(val_ds) == 8
    assert len(test_ds) == 8

    train_paths = {s[2] for s in train_ds.samples}
    val_paths = {s[2] for s in val_ds.samples}
    test_paths = {s[2] for s in test_ds.samples}
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)
    assert train_paths.isdisjoint(val_paths)

    tensor, label = train_ds[0]
    assert tensor.shape == (3, 128, 128)
    assert 0 <= label < 8


def test_trainer_end_to_end_saves_and_reloads_checkpoint(tmp_path: Path) -> None:
    """Vérifie la boucle d'entraînement complète, le chronométrage C2 et la sérialisation du checkpoint .pt."""
    set_global_seed(42)
    manifest_csv, img_root = _write_synthetic_split_dataset(tmp_path)

    train_ds = AHEManifestDataset(manifest_csv, img_root, split="train", image_size=96)
    val_ds = AHEManifestDataset(manifest_csv, img_root, split="val", image_size=96)

    train_loader = create_seeded_dataloader(train_ds, batch_size=8, shuffle=True, seed=42)
    val_loader = create_seeded_dataloader(val_ds, batch_size=8, shuffle=False, seed=42)

    model = HeritageCNNFromScratch(num_classes=8, base_channels=12, dropout=0.1)
    ckpt_path = tmp_path / "models" / "cnn_scratch_test.pt"

    summary = train_vision_classifier(
        model=model,
        model_kind="cnn_scratch",
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint_path=ckpt_path,
        epochs=2,
        learning_rate=2e-3,
        patience=3,
        use_amp=False,
        seed=42,
        device=torch.device("cpu"),
    )

    assert ckpt_path.exists()
    assert summary.epochs_ran == 2
    assert summary.best_epoch in {1, 2}
    assert summary.total_training_time_sec >= 0.0

    # Test de rechargement via build_vision_model standard (base_channels=48)
    std_model = build_vision_model("cnn_scratch")
    ckpt_std = tmp_path / "models" / "cnn_std.pt"
    train_vision_classifier(
        model=std_model,
        model_kind="cnn_scratch",
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint_path=ckpt_std,
        epochs=1,
        learning_rate=1e-3,
        use_amp=False,
        seed=42,
        device=torch.device("cpu"),
    )
    reloaded_model, payload = load_vision_checkpoint(ckpt_std, device=torch.device("cpu"))
    assert payload["model_kind"] == "cnn_scratch"
    assert len(payload["classes"]) == 8
    with torch.no_grad():
        preds = reloaded_model(torch.randn(2, 3, 96, 96))
    assert preds.shape == (2, 8)


def test_colab_notebook_is_valid_json_and_excludes_test_split_from_training() -> None:
    """Vérifie que le notebook Colab existe, est un ipynb valide et n'utilise pas 'test' pendant l'entraînement."""
    nb_path = PROJECT_ROOT / "notebooks" / "01_vision_training_colab.ipynb"
    assert nb_path.exists()
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    code_sources = "\n".join(
        "".join(cell["source"]) for cell in nb_data["cells"] if cell["cell_type"] == "code"
    )
    assert "HeritageCNNFromScratch" in code_sources or "build_vision_model('cnn_scratch')" in code_sources
    assert "resnet50" in code_sources
    assert "split='test'" not in code_sources, "Le notebook d'entraînement ne doit jamais charger le split de test !"
