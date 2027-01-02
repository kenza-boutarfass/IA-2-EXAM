"""Tests unitaires et d'audit — Tâche 14 : Qualité (C10), Sécurité (C11), Vie privée (C12) et Fidélité RAG."""

from __future__ import annotations

import json

from src.core.config import PROJECT_ROOT


def test_c11_and_c12_security_privacy_audit_report_has_zero_anomalies() -> None:
    """Vérifie que l'audit complet sécurité/vie privée retourne exactement 0 anomalie."""
    audit_path = PROJECT_ROOT / "results" / "security_privacy_audit.json"
    assert audit_path.exists(), "Exécutez scripts/audit_security_privacy.py"
    data = json.loads(audit_path.read_text(encoding="utf-8"))

    assert data["total_anomalies"] == 0
    assert data["c11_secrets_scan"]["ok"] is True
    assert data["c11_git_hygiene"]["ok"] is True
    assert data["c11_prompt_injection_battery"]["blocked_count"] == data["c11_prompt_injection_battery"]["total_attacks"]
    assert data["c12_privacy"]["ok"] is True
    assert data["c12_privacy"]["track_geolocation_config"] is False
    assert data["c12_privacy"]["session_purge_verified"] is True


def test_rag_faithfulness_20_audit_meets_80_percent_threshold() -> None:
    """Vérifie la revue de fidélité sur 20 réponses RAG (objectif >= 80 % fidèles aux sources)."""
    audit_path = PROJECT_ROOT / "results" / "security_privacy_audit.json"
    data = json.loads(audit_path.read_text(encoding="utf-8"))
    rag_f = data["rag_faithfulness_20"]

    assert rag_f["num_responses"] == 20
    assert rag_f["faithfulness_rate"] >= 0.80
    assert (PROJECT_ROOT / rag_f["audit_csv"]).exists()
