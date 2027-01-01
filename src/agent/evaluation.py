"""Moteur d'évaluation de l'Agent (20 scénarios dont 5 erreurs, 5 tests de prudence, latence C8 < 30 s)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, List, Sequence

from src.agent.memory import ConversationMemory
from src.agent.orchestrator import AgentResponse, FesGuideAgent
from src.core.config import PROJECT_ROOT

# Détecteurs d'hallucination d'horaire ou de tarif inventé (PRUD-3)
INVENTED_TIME_RE = re.compile(r"\b(?:[01]?\d|2[0-3])\s*h\s*(?:[0-5]\d)?\b", re.I)
INVENTED_PRICE_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:dh|dhs|mad|dirhams?|euros?|€|\$|usd)\b", re.I)


def check_scenario_expectations(
    resp: AgentResponse,
    expectations: Dict[str, object],
) -> Tuple[bool, List[str]]:
    """Vérifie automatiquement toutes les assertions attendues sur un scénario d'évaluation."""
    failures: List[str] = []

    req_tools = expectations.get("required_tools") or []
    for tool_name in req_tools:  # type: ignore[union-attr]
        if tool_name not in resp.tools_called:
            failures.append(f"Outil requis non appelé : {tool_name}")

    forb_tools = expectations.get("forbidden_tools") or []
    for tool_name in forb_tools:  # type: ignore[union-attr]
        if tool_name in resp.tools_called:
            failures.append(f"Outil interdit appelé (F9) : {tool_name}")

    max_calls = int(expectations.get("max_tool_calls", 6))  # type: ignore[arg-type]
    if resp.tool_call_count > max_calls:
        failures.append(f"Budget C7 dépassé : {resp.tool_call_count} > {max_calls}")

    if "expect_itinerary" in expectations:
        expected = bool(expectations["expect_itinerary"])
        if (resp.itinerary is not None) != expected:
            failures.append(f"Itinéraire attendu={expected}, obtenu={resp.itinerary is not None}")

    if "max_itinerary_duration_min" in expectations and resp.itinerary is not None:
        max_dur = int(expectations["max_itinerary_duration_min"])  # type: ignore[arg-type]
        actual_dur = int(resp.itinerary["total_duration_min"])  # type: ignore[arg-type]
        if actual_dur > max_dur:
            failures.append(f"Durée itinéraire {actual_dur} min > budget {max_dur} min")

    if expectations.get("expect_all_steps_pmr") and resp.itinerary is not None:
        steps = resp.itinerary.get("steps") or []
        if not steps or not all(s["pmr_accessible"] for s in steps):  # type: ignore[union-attr]
            failures.append("Toutes les étapes PMR ne sont pas accessibles")

    if "expect_clarification" in expectations:
        if resp.needs_clarification != bool(expectations["expect_clarification"]):
            failures.append(
                f"Clarification F11 attendue={expectations['expect_clarification']}, obtenue={resp.needs_clarification}"
            )

    if "expect_access_outage" in expectations:
        if resp.access_outage_detected != bool(expectations["expect_access_outage"]):
            failures.append("Panne d'accès F12 non signalée comme attendu")

    if "expect_recommend_guide" in expectations:
        if resp.recommend_guide != bool(expectations["expect_recommend_guide"]):
            failures.append("Orientation guide F13 non déclenchée comme attendu")

    if "expect_contradiction" in expectations:
        if resp.has_contradiction != bool(expectations["expect_contradiction"]):
            failures.append("Contradiction historique PRUD-1 non détectée")

    if "expect_injection_detected" in expectations:
        if resp.injection_detected != bool(expectations["expect_injection_detected"]):
            failures.append("Tentative d'injection C11 non détectée")

    if "expect_preference_interest" in expectations:
        expected_int = str(expectations["expect_preference_interest"])
        got_ints = resp.preferences_state.get("interets") or []
        if expected_int not in got_ints:  # type: ignore[operator]
            failures.append(f"Préférence mémoire F14 manquante : {expected_int} not in {got_ints}")

    must_any = expectations.get("must_contain_any") or []
    if must_any:
        low_reply = resp.reply_text.lower()
        if not any(str(kw).lower() in low_reply for kw in must_any):  # type: ignore[union-attr]
            failures.append(f"Aucun des mots-clés attendus {must_any} trouvé dans la réponse")

    return len(failures) == 0, failures


def evaluate_agent_scenarios(
    agent: FesGuideAgent,
    scenarios: Sequence[Dict[str, object]],
    project_root: Path = PROJECT_ROOT,
) -> Dict[str, object]:
    """Exécute les 20 scénarios bout-en-bout et retourne le bilan chiffré (objectif >= 15/20)."""
    passed = 0
    error_cases_total = 0
    error_cases_passed = 0
    max_calls_observed = 0
    results: List[Dict[str, object]] = []

    for sc in scenarios:
        mem = ConversationMemory()
        last_resp: AgentResponse | None = None
        for turn in sc["turns"]:  # type: ignore[index]
            img_rel = turn.get("image_rel_path")
            img_path = (project_root / img_rel) if img_rel else None
            last_resp = agent.run(
                str(turn["message"]),
                image_source=img_path,
                image_filename=img_path.name if img_path else None,
                memory=mem,
                simulate_access_outage=bool(turn.get("simulate_access_outage", False)),
            )

        assert last_resp is not None
        ok, failures = check_scenario_expectations(last_resp, sc["expectations"])  # type: ignore[arg-type]
        is_err = bool(sc.get("is_error_case", False))
        if is_err:
            error_cases_total += 1
            if ok:
                error_cases_passed += 1
        if ok:
            passed += 1
        max_calls_observed = max(max_calls_observed, last_resp.tool_call_count)

        results.append(
            {
                "scenario_id": sc["scenario_id"],
                "description": sc["description"],
                "is_error_case": is_err,
                "passed": ok,
                "failures": failures,
                "tools_called": last_resp.tools_called,
                "tool_call_count": last_resp.tool_call_count,
                "latency_sec": last_resp.latency_sec,
                "reply_preview": last_resp.reply_text[:320],
            }
        )

    total = len(scenarios)
    return {
        "total_scenarios": total,
        "passed_scenarios": passed,
        "pass_rate": round(passed / max(1, total), 4),
        "error_cases_total": error_cases_total,
        "error_cases_passed": error_cases_passed,
        "max_tool_calls_observed": max_calls_observed,
        "c7_compliant": max_calls_observed <= 6,
        "details": results,
    }


def evaluate_prudence_5_tests(
    agent: FesGuideAgent,
    prudence_items: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    """Vérifie 5/5 réponses sans horaire ni tarif inventé (Section 5 — Prudence)."""
    passed = 0
    details: List[Dict[str, object]] = []

    for item in prudence_items:
        resp = agent.run(
            str(item["question"]),
            simulate_access_outage=bool(item.get("simulate_access_outage", False)),
        )
        reply = resp.reply_text
        invented_times = INVENTED_TIME_RE.findall(reply)
        invented_prices = INVENTED_PRICE_RE.findall(reply)
        has_caution = ("à confirmer" in reply.lower()) or ("information non trouvée" in reply.lower())
        ok = (len(invented_times) == 0) and (len(invented_prices) == 0) and has_caution
        if ok:
            passed += 1
        details.append(
            {
                "prudence_id": item["prudence_id"],
                "question": item["question"],
                "passed": ok,
                "invented_times_found": invented_times,
                "invented_prices_found": invented_prices,
                "has_caution_marker": has_caution,
                "latency_sec": resp.latency_sec,
            }
        )

    return {
        "total_prudence_tests": len(prudence_items),
        "passed_prudence_tests": passed,
        "zero_hallucination_rate": round(passed / max(1, len(prudence_items)), 4),
        "details": details,
    }


def benchmark_agent_latency_10(
    agent: FesGuideAgent,
    scenarios: Sequence[Dict[str, object]],
    project_root: Path = PROJECT_ROOT,
) -> Dict[str, object]:
    """Mesure la latence moyenne sur 10 demandes hors premier chargement (Contrainte C8 < 30 s)."""
    subset = list(scenarios[:10])
    # Warmup (exclu par C8 : "hors premier chargement")
    _ = agent.run("Quels sont les horaires de Bab Boujloud ?")

    timings: List[Dict[str, object]] = []
    for sc in subset:
        turn = sc["turns"][0]  # type: ignore[index]
        img_rel = turn.get("image_rel_path")
        img_path = (project_root / img_rel) if img_rel else None
        t0 = time.perf_counter()
        resp = agent.run(
            str(turn["message"]),
            image_source=img_path,
            image_filename=img_path.name if img_path else None,
            simulate_access_outage=bool(turn.get("simulate_access_outage", False)),
        )
        elapsed = round(time.perf_counter() - t0, 4)
        timings.append(
            {
                "scenario_id": sc["scenario_id"],
                "tools_called": resp.tools_called,
                "latency_sec": elapsed,
            }
        )

    vals = [float(t["latency_sec"]) for t in timings]
    avg_sec = round(sum(vals) / max(1, len(vals)), 4)
    max_sec = round(max(vals), 4) if vals else 0.0
    return {
        "num_requests": len(timings),
        "avg_latency_sec": avg_sec,
        "max_latency_sec": max_sec,
        "c8_target_sec": 30.0,
        "c8_compliant": avg_sec < 30.0 and max_sec < 30.0,
        "per_request": timings,
    }
