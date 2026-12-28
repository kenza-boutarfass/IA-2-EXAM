"""Suite de tests unitaires — Tâche 01 : Configuration, Reproductibilité & Sécurité Git (C1, C9, C10, C11, C12)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from src.core.config import PROJECT_ROOT, load_config
from src.core.reproducibility import set_global_seed
from src.security import scan_repository_for_secrets, scan_text_for_secrets


def test_config_loads_and_enforces_constraints() -> None:
    """Vérifie que settings.yaml respecte les contraintes F1, F2, C6, C7, C8, C12."""
    cfg = load_config()
    assert cfg.project.seed == 42
    assert len(cfg.vision.classes) == 8
    assert "colonne" in cfg.vision.classes
    assert "gargouille" in cfg.vision.classes
    assert cfg.vision.max_upload_mb == 10
    assert cfg.vision.top_k == 3
    assert cfg.rag.min_documents >= 20
    assert cfg.agent.min_tools_available >= 4
    assert cfg.agent.max_tool_calls_per_request <= 6
    assert cfg.agent.target_latency_seconds <= 30
    assert cfg.privacy.track_geolocation is False
    assert cfg.privacy.blur_faces_on_upload is True


def test_privacy_forbids_geolocation(tmp_path: Path) -> None:
    """Vérifie que l'activation du suivi GPS lève immédiatement une erreur (C12)."""
    bad_yaml = (PROJECT_ROOT / "configs" / "settings.yaml").read_text(encoding="utf-8")
    bad_yaml = bad_yaml.replace("track_geolocation: false", "track_geolocation: true")
    bad_file = tmp_path / "bad_settings.yaml"
    bad_file.write_text(bad_yaml, encoding="utf-8")

    with pytest.raises(ValueError, match="C12"):
        load_config(bad_file)


def test_global_seed_determinism() -> None:
    """Vérifie qu'une même graine produit exactement les mêmes séquences pseudo-aléatoires (C9)."""
    summary_1 = set_global_seed(1234)
    py_seq_1 = [random.random() for _ in range(5)]
    np_seq_1 = np.random.rand(5).tolist()

    summary_2 = set_global_seed(1234)
    py_seq_2 = [random.random() for _ in range(5)]
    np_seq_2 = np.random.rand(5).tolist()

    assert summary_1["seed"] == 1234
    assert summary_2["seed"] == 1234
    assert py_seq_1 == py_seq_2
    assert np_seq_1 == np_seq_2

    with pytest.raises(ValueError):
        set_global_seed(-5)


def test_gitignore_protects_secrets_models_and_datasets() -> None:
    """Vérifie que .gitignore bloque bien .env, les poids de modèles et les datasets bruts (C11)."""
    gitignore_path = PROJECT_ROOT / ".gitignore"
    assert gitignore_path.exists()
    content = gitignore_path.read_text(encoding="utf-8")

    required_entries = [".env", "models/**/*.pt", "models/**/*.safetensors", "data/raw/", "*.jpg", "*.png"]
    for entry in required_entries:
        assert entry in content, f"Entrée manquante dans .gitignore : {entry}"


def test_secret_scanner_detects_leaks_and_repo_is_clean() -> None:
    """Vérifie que le détecteur de secrets fonctionne et que le dépôt actuel est 100 % propre (C11)."""
    fake_key = "sk-" + ("A1b2C3d4E5" * 3)
    detected = scan_text_for_secrets(f"API_KEY={fake_key}")
    assert "OpenAI API Key" in detected

    violations = scan_repository_for_secrets(PROJECT_ROOT)
    assert violations == [], f"Secrets détectés dans le dépôt : {violations}"
