"""Tests unitaires et d'intégration — Tâche 10 : 20 lieux sourcés de Fès, Dijkstra, AccessTool (F12/F13) et ItineraryTool."""

from __future__ import annotations

from src.tools.access_tool import AccessTool
from src.tools.itinerary_tool import ItineraryTool
from src.tools.places_db import FesPlacesGraph


def test_fes_places_database_has_exactly_20_connected_sourced_places() -> None:
    """Vérifie le référentiel des 20 lieux de Fès, la connexité du graphe et la prudence PRUD-3."""
    graph = FesPlacesGraph.load()
    assert len(graph.places) == 20

    # Vérifie que chaque lieu est sourcé, daté et marqué 'a_confirmer' (zéro horaire inventé)
    for rec in graph.places.values():
        assert rec.source_doc_id.startswith("doc_")
        assert len(rec.source_date) == 10
        assert rec.hours_status == "a_confirmer"
        assert rec.recommended_visit_min >= 15

    # Vérifie la connexité complète du graphe (chaque lieu joignable depuis Bab Boujloud)
    for pid in graph.places:
        walk_norm = graph.shortest_walk_minutes("bab_boujloud", pid, mobility="normale")
        walk_slow = graph.shortest_walk_minutes("bab_boujloud", pid, mobility="lente")
        assert walk_norm >= 0
        if pid != "bab_boujloud":
            assert walk_slow > walk_norm


def test_access_tool_handles_normal_lookup_unknown_place_and_f12_outage() -> None:
    """Vérifie AccessTool : résolution par alias, lieu inconnu et panne simulée F12 -> 'à confirmer' + guide F13."""
    tool = AccessTool()

    res_ok = tool.check("Bou Inania")
    assert res_ok.status == "ok"
    assert res_ok.place_id == "medersa_bou_inania"
    assert res_ok.hours_status == "a_confirmer"
    assert res_ok.recommend_guide is True
    assert "visitmorocco.com" in res_ok.guide_contact["website"]

    res_down = tool.check("Médersa Bou Inania", simulate_outage=True)
    assert res_down.status == "outage_fallback"
    assert res_down.hours_status == "a_confirmer"
    assert "à confirmer" in res_down.hours_text.lower()
    assert res_down.recommend_guide is True
    assert res_down.warning is not None and "panne" in res_down.warning.lower()

    res_missing = tool.check("Monument Imaginaire XYZ")
    assert res_missing.status == "not_found"
    assert res_missing.hours_status == "a_confirmer"
    assert res_missing.recommend_guide is True


def test_itinerary_tool_respects_budget_interests_mobility_and_f12_outage() -> None:
    """Vérifie Scénario 1 (médersas, 3h=180min, marche lente), filtre PMR strict et repli sur panne F12."""
    planner = ItineraryTool()

    # Scénario 1 du cahier des charges : médersas, 3 heures (180 min), marche lente
    plan_s1 = planner.plan(duree_min=180, interets=["medersas"], mobilite="lente")
    assert len(plan_s1.steps) >= 2
    assert plan_s1.total_duration_min <= 180
    assert any("medersas" in s.matched_interests for s in plan_s1.steps)
    assert plan_s1.steps[0].walk_from_previous_min == 0

    # Filtrage PMR strict : toutes les étapes doivent avoir pmr_accessible == True
    plan_pmr = planner.plan(duree_min=150, interets=["jardins", "musees", "architecture"], mobilite="pmr")
    assert len(plan_pmr.steps) >= 2
    assert plan_pmr.total_duration_min <= 150
    assert all(step.pmr_accessible is True for step in plan_pmr.steps)

    # Panne simulée de l'outil d'accès (F12) : l'itinéraire continue de fonctionner et marque 'à confirmer'
    plan_outage = planner.plan(
        duree_min=120,
        interets=["architecture"],
        mobilite="normale",
        simulate_access_outage=True,
    )
    assert plan_outage.access_outage_detected is True
    assert len(plan_outage.steps) >= 2
    assert all(s.access_hours_status == "a_confirmer" and "à confirmer" in s.access_hours_text.lower() for s in plan_outage.steps)
