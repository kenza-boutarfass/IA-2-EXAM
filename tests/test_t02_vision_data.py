"""Tests unitaires et d'intégration — Tâche 02 : Pipeline Vision C4, Vie privée C12 et Jeux Fès-50 / OOD-20."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.core.config import PROJECT_ROOT
from src.vision.data_pipeline import (
    CANONICAL_8_CLASSES,
    ImageRecord,
    compute_pil_dhash,
    dhash_int_to_hex,
    normalize_ahe_class_name,
    scan_and_deduplicate_dataset,
    stratified_group_split,
    verify_split_integrity,
)
from src.vision.privacy import blur_regions, mask_faces_in_pil_image
from src.vision.wikimedia_collector import clean_html_text, is_open_wikimedia_license


def _make_textured_image(seed: int, size: tuple[int, int] = (96, 96)) -> Image.Image:
    """Génère une image synthétique texturée déterministe avec un dHash distinct."""
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 256, size=(12, 12, 3), dtype=np.uint8)
    small = Image.fromarray(grid, mode="RGB")
    return small.resize(size, Image.Resampling.BICUBIC)


def test_ahe_class_filtering_keeps_only_8_target_classes() -> None:
    """Vérifie que les 10 dossiers AHE sont filtrés exactement sur nos 8 classes (altar et apse exclus)."""
    assert normalize_ahe_class_name("column") == "colonne"
    assert normalize_ahe_class_name("dome(outer)") == "dome_exterieur"
    assert normalize_ahe_class_name("dome(inner)") == "dome_interieur"
    assert normalize_ahe_class_name("flying_buttress") == "arc_boutant"
    assert normalize_ahe_class_name("stained_glass") == "vitrail"
    assert normalize_ahe_class_name("bell_tower") == "clocher"
    assert normalize_ahe_class_name("vault") == "voute"
    assert normalize_ahe_class_name("gargoyle") == "gargouille"
    assert normalize_ahe_class_name("altar") is None
    assert normalize_ahe_class_name("apse") is None


def test_deduplication_and_monument_group_split_prevent_leakage(tmp_path: Path) -> None:
    """Vérifie C4 : suppression des doublons exacts/quasi-doublons et maintien ensemble des vues d'un monument."""
    root = tmp_path / "ahe_mock"
    # On crée 8 classes valides + 1 classe exclue (altar)
    for idx_cls, cls_folder in enumerate(
        ["column", "vault", "dome(outer)", "dome(inner)", "bell_tower", "stained_glass", "flying_buttress", "gargoyle"]
    ):
        cdir = root / cls_folder
        cdir.mkdir(parents=True)
        for k in range(10):
            img = _make_textured_image(seed=idx_cls * 1000 + k)
            img.save(cdir / f"img_{k:03d}.png")

    # Ajout de deux vues distinctes d'un MÊME monument nommé (C4 : doivent rester dans le même split)
    view_a = _make_textured_image(seed=99001)
    view_b = _make_textured_image(seed=99002)
    view_a.save(root / "column" / "medersa_bou_inania_view1.png")
    view_b.save(root / "column" / "medersa_bou_inania_view2.png")

    # Vérifie que des préfixes génériques Kaggle ('train_001.png', 'train_002.png') ne fusionnent PAS tout le dataset
    _make_textured_image(seed=88001).save(root / "vault" / "train_0001.png")
    _make_textured_image(seed=88002).save(root / "vault" / "train_0002.png")

    # Ajout d'un doublon binaire exact qui doit être éliminé
    dup_bytes = (root / "column" / "img_000.png").read_bytes()
    (root / "column" / "img_000_copy.png").write_bytes(dup_bytes)

    # Ajout d'une image de classe exclue (altar)
    (root / "altar").mkdir()
    _make_textured_image(seed=77777).save(root / "altar" / "altar_01.png")

    records, stats = scan_and_deduplicate_dataset(root)
    assert stats["excluded_other_classes"] == 1
    assert stats["exact_duplicates_removed"] == 1
    assert stats["kept_images"] == 84  # 8*10 + 2 vues monument + 2 fichiers préfixe générique train_

    assigned = stratified_group_split(records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    report = verify_split_integrity(assigned)
    assert report["valid"] is True
    assert report["counts_by_split"]["val"] > 0 and report["counts_by_split"]["test"] > 0

    bou_inania_splits = {r.split for r in assigned if "medersa_bou_inania" in r.relative_path}
    assert len(bou_inania_splits) == 1, "Les vues d'un même monument ont fuité entre plusieurs splits !"


def test_verify_split_integrity_detects_cross_split_leak() -> None:
    """Vérifie que l'auditeur C4 lève une AssertionError si un groupe ou quasi-doublon fuite entre train et test."""
    img = _make_textured_image(seed=555)
    dhex = dhash_int_to_hex(compute_pil_dhash(img))
    leaked_records = [
        ImageRecord("colonne/a.jpg", "colonne", "sha_a", dhex, "m1", "grp_001", "train"),
        ImageRecord("colonne/b.jpg", "colonne", "sha_b", dhex, "m2", "grp_002", "test"),
    ]
    with pytest.raises(AssertionError, match="Fuite perceptuelle"):
        verify_split_integrity(leaked_records)


def test_privacy_face_blurring_and_exif_stripping() -> None:
    """Vérifie C12 : floutage effectif des régions détectées et suppression des métadonnées EXIF."""
    arr = np.zeros((120, 120, 3), dtype=np.uint8)
    # Damier haute fréquence dans la zone centrale (30:90, 30:90)
    arr[30:90:2, 30:90:2] = 255
    variance_before = float(np.var(arr[35:85, 35:85]))
    blurred = blur_regions(arr, [(30, 30, 60, 60)])
    variance_after = float(np.var(blurred[35:85, 35:85]))
    assert variance_after < variance_before * 0.25

    pil_with_exif = Image.fromarray(arr, mode="RGB")
    exif = pil_with_exif.getexif()
    exif[0x010E] = "GPS_TEST_METADATA"
    res = mask_faces_in_pil_image(pil_with_exif)
    assert res.exif_stripped is True
    assert len(res.image.getexif()) == 0


def test_wikimedia_license_validator() -> None:
    """Vérifie PRUD-4 : seules les licences libres explicites sont acceptées."""
    assert is_open_wikimedia_license("CC BY-SA 4.0") is True
    assert is_open_wikimedia_license("CC0") is True
    assert is_open_wikimedia_license("Public domain") is True
    assert is_open_wikimedia_license("All rights reserved") is False
    assert is_open_wikimedia_license("") is False
    assert clean_html_text('<a href="https://example.org">Jean Dupont</a>') == "Jean Dupont"


def test_curated_fes50_and_ood20_manifests_and_files_exist() -> None:
    """Vérifie que les 50 photos de Fès (<= 4 classes) et les 20 images OOD (zellige, mouqarnas, minaret) sont prêtes."""
    fes_csv = PROJECT_ROOT / "data" / "fes_photos" / "fes_50_manifest.csv"
    ood_csv = PROJECT_ROOT / "data" / "ood_photos" / "ood_20_manifest.csv"
    assert fes_csv.exists(), "Manifeste fes_50_manifest.csv manquant"
    assert ood_csv.exists(), "Manifeste ood_20_manifest.csv manquant"

    with fes_csv.open("r", encoding="utf-8") as f:
        fes_rows = list(csv.DictReader(f))
    with ood_csv.open("r", encoding="utf-8") as f:
        ood_rows = list(csv.DictReader(f))

    assert len(fes_rows) == 50
    fes_classes = {row["label"] for row in fes_rows}
    assert len(fes_classes) <= 4
    assert fes_classes.issubset(set(CANONICAL_8_CLASSES))

    assert len(ood_rows) == 20
    ood_categories = {row["label"] for row in ood_rows}
    assert {"zellige", "mouqarnas", "minaret"}.issubset(ood_categories)

    # Zéro doublon SHA-256 sur l'ensemble des 70 images externes/OOD + licences et fichiers locaux vérifiés
    all_shas = [r["sha256"] for r in fes_rows + ood_rows]
    assert len(set(all_shas)) == 70

    for row in fes_rows:
        assert is_open_wikimedia_license(row["license_short_name"])
        img_file = PROJECT_ROOT / "data" / "fes_photos" / "images" / row["local_filename"]
        assert img_file.exists() and img_file.stat().st_size <= 10 * 1024 * 1024

    for row in ood_rows:
        assert is_open_wikimedia_license(row["license_short_name"])
        img_file = PROJECT_ROOT / "data" / "ood_photos" / "images" / row["local_filename"]
        assert img_file.exists() and img_file.stat().st_size <= 10 * 1024 * 1024
