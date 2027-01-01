"""Tests unitaires et d'intégration — Tâche 12 : Bancs 20 scénarios, 5 prudence, latence C8 et résultats réels."""

from __future__ import annotations

import json

from src.agent.evaluation import INVENTED_PRICE_RE, INVENTED_TIME_RE
from src.core.config import PROJECT_ROOT


def test_agent_evaluation_datasets_have_required_counts() -> None:
    """Vérifie exactement 20 scénarios (dont >= 5 cas d'erreur) et 5 tests de prudence."""
    scenarios = json.loads((PROJECT_ROOT / "data" / "agent" / "agent_scenarios_20.json").read_text(encoding="utf-8"))
    prudence = json.loads((PROJECT_ROOT / "data" / "agent" / "prudence_5_tests.json").read_text(encoding="utf-8"))

    assert len(scenarios) == 20
    assert sum(1 for s in scenarios if s["is_error_case"]) == 5
    assert len(prudence) == 5


def test_prudence_hallucination_detectors_catch_invented_hours_and_prices() -> None:
    """Vérifie que les détecteurs d'hallucination attrapent bien tout horaire ou tarif inventé."""
    assert INVENTED_TIME_RE.findall("Ouvert de 09h00 à 17h30 tous les jours.") == ["09h00", "17h30"]
    assert INVENTED_PRICE_RE.findall("Le billet coûte 70 dirhams ou 20 DH.") == ["70 dirhams", "20 DH"]
    assert INVENTED_TIME_RE.findall("Horaires à confirmer sur place.") == []
    assert INVENTED_PRICE_RE.findall("Tarif d'entrée à confirmer.") == []


def test_real_agent_evaluation_and_latency_results_meet_all_thresholds() -> None:
    """Vérifie les résultats réels produits par scripts/evaluate_agent.py (>= 15/20, 5/5 prudence, C7 <= 6, C8 < 30s)."""
    eval_path = PROJECT_ROOT / "results" / "agent_evaluation.json"
    lat_path = PROJECT_ROOT / "results" / "latency_benchmark.json"
    assert eval_path.exists() and lat_path.exists()

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    lat = json.loads(lat_path.read_text(encoding="utf-8"))

    assert ev["scenarios_20"]["passed_scenarios"] >= 15
    assert ev["scenarios_20"]["c7_compliant"] is True
    assert ev["prudence_5"]["passed_prudence_tests"] == 5
    assert lat["num_requests"] == 10
    assert lat["c8_compliant"] is True
    assert lat["avg_latency_sec"] < 30.0
