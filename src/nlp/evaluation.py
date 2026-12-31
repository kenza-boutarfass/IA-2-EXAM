"""Évaluation rigoureuse Avant / Après Fine-Tuning sur les 50 messages de test manuels (Section 5).

Mesure :
- Taux de JSON valide conforme au schéma Pydantic `F5` (objectif >= 95 %).
- F1 par champ (`lieu`, `duree`, `interets`, `mobilite`) et F1 macro des 4 champs.
- Exact Match complet sur les 4 champs simultanément.
- Génération du tableau comparatif Markdown Avant (Few-Shot) vs Après (QLoRA).
"""

from __future__ import annotations

import unicodedata
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.nlp.schema import VisitDatasetExample, VisitPreferences, parse_visit_preferences_json


def _norm_lieu(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_str = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower().strip()
    return " ".join(ascii_str.split()) or None


def _compute_prf1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _score_optional_scalar_field(
    golds: Sequence[object],
    preds: Sequence[object],
) -> Dict[str, float]:
    """Calcule Précision / Rappel / F1 + Exact Accuracy sur un champ optionnel (`lieu`, `duree`, `mobilite`)."""
    tp = fp = fn = exact = 0
    for g, p in zip(golds, preds):
        if g == p:
            exact += 1
        if g is None and p is None:
            continue
        if g is not None and p == g:
            tp += 1
        elif g is None and p is not None:
            fp += 1
        elif g is not None and p is None:
            fn += 1
        else:
            # Les deux sont non-nuls mais différents -> 1 faux positif + 1 faux négatif
            fp += 1
            fn += 1
    metrics = _compute_prf1(tp, fp, fn)
    metrics["exact_accuracy"] = round(exact / float(max(1, len(golds))), 4)
    return metrics


def _score_multilabel_interests(
    gold_sets: Sequence[Set[str]],
    pred_sets: Sequence[Set[str]],
) -> Dict[str, float]:
    """Calcule micro-F1 et exact match sur la liste `interets`."""
    tp = fp = fn = exact = 0
    for g_set, p_set in zip(gold_sets, pred_sets):
        if g_set == p_set:
            exact += 1
        tp += len(g_set & p_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)
    metrics = _compute_prf1(tp, fp, fn)
    metrics["exact_accuracy"] = round(exact / float(max(1, len(gold_sets))), 4)
    return metrics


@dataclass(frozen=True)
class ExtractionEvalSummary:
    """Résultat agrégé d'une configuration d'extraction (`few_shot_base` ou `qlora_finetuned`)."""

    mode_name: str
    num_examples: int
    valid_json_count: int
    valid_json_rate: float
    exact_match_all_fields_rate: float
    field_metrics: Dict[str, Dict[str, float]]
    macro_f1_4_fields: float
    invalid_samples: List[Dict[str, str]]


def evaluate_extraction_predictions(
    examples: Sequence[VisitDatasetExample],
    raw_outputs: Sequence[str],
    mode_name: str,
) -> ExtractionEvalSummary:
    """Évalue une liste de sorties brutes LLM face aux annotations de référence (`test_manual.jsonl`)."""
    if len(examples) != len(raw_outputs):
        raise ValueError("Le nombre de sorties prédites doit correspondre au nombre d'exemples.")
    if not examples:
        raise ValueError("La liste des exemples d'évaluation est vide.")

    valid_count = 0
    exact_all = 0
    invalid_samples: List[Dict[str, str]] = []

    gold_lieux: List[Optional[str]] = []
    pred_lieux: List[Optional[str]] = []
    gold_durees: List[Optional[int]] = []
    pred_durees: List[Optional[int]] = []
    gold_mobs: List[Optional[str]] = []
    pred_mobs: List[Optional[str]] = []
    gold_ints: List[Set[str]] = []
    pred_ints: List[Set[str]] = []

    for ex, raw in zip(examples, raw_outputs):
        gold = ex.target
        parsed, err = parse_visit_preferences_json(raw)

        g_lieu = _norm_lieu(gold.lieu)
        g_dur = gold.duree
        g_mob = gold.mobilite
        g_int = set(gold.interets)

        gold_lieux.append(g_lieu)
        gold_durees.append(g_dur)
        gold_mobs.append(g_mob)
        gold_ints.append(g_int)

        if parsed is None:
            invalid_samples.append(
                {"example_id": ex.example_id, "error": err or "parse_error", "raw_output": raw[:300]}
            )
            pred_lieux.append(None)
            pred_durees.append(None)
            pred_mobs.append(None)
            pred_ints.append(set())
            continue

        valid_count += 1
        p_lieu = _norm_lieu(parsed.lieu)
        p_dur = parsed.duree
        p_mob = parsed.mobilite
        p_int = set(parsed.interets)

        pred_lieux.append(p_lieu)
        pred_durees.append(p_dur)
        pred_mobs.append(p_mob)
        pred_ints.append(p_int)

        if (p_lieu == g_lieu) and (p_dur == g_dur) and (p_mob == g_mob) and (p_int == g_int):
            exact_all += 1

    f_lieu = _score_optional_scalar_field(gold_lieux, pred_lieux)
    f_duree = _score_optional_scalar_field(gold_durees, pred_durees)
    f_interets = _score_multilabel_interests(gold_ints, pred_ints)
    f_mobilite = _score_optional_scalar_field(gold_mobs, pred_mobs)

    field_metrics = {
        "lieu": f_lieu,
        "duree": f_duree,
        "interets": f_interets,
        "mobilite": f_mobilite,
    }
    macro_f1 = round(
        (f_lieu["f1"] + f_duree["f1"] + f_interets["f1"] + f_mobilite["f1"]) / 4.0,
        4,
    )
    n = len(examples)
    return ExtractionEvalSummary(
        mode_name=mode_name,
        num_examples=n,
        valid_json_count=valid_count,
        valid_json_rate=round(valid_count / float(n), 4),
        exact_match_all_fields_rate=round(exact_all / float(n), 4),
        field_metrics=field_metrics,
        macro_f1_4_fields=macro_f1,
        invalid_samples=invalid_samples,
    )


def render_finetuning_comparison_markdown(
    before_summary: ExtractionEvalSummary,
    after_summary: ExtractionEvalSummary,
    base_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    training_time_sec: Optional[float] = None,
) -> str:
    """Génère le tableau comparatif Avant (Few-Shot) vs Après (QLoRA) exigé Section 5 & C5."""
    delta_json = round((after_summary.valid_json_rate - before_summary.valid_json_rate) * 100.0, 2)
    delta_f1 = round(after_summary.macro_f1_4_fields - before_summary.macro_f1_4_fields, 4)

    lines = [
        f"# Comparaison Fine-tuning QLoRA (F5) — `{base_model_name}` sur {after_summary.num_examples} tests manuels",
        "",
        "| Configuration | JSON valide (obj. ≥ 95 %) | F1 `lieu` | F1 `duree` | F1 `interets` | F1 `mobilite` | **F1 macro (4 champs)** | Exact Match complet |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **Avant — Base Few-Shot** | `{before_summary.valid_json_rate*100:.1f}%` ({before_summary.valid_json_count}/{before_summary.num_examples}) | "
            f"`{before_summary.field_metrics['lieu']['f1']:.4f}` | `{before_summary.field_metrics['duree']['f1']:.4f}` | "
            f"`{before_summary.field_metrics['interets']['f1']:.4f}` | `{before_summary.field_metrics['mobilite']['f1']:.4f}` | "
            f"**`{before_summary.macro_f1_4_fields:.4f}`** | `{before_summary.exact_match_all_fields_rate*100:.1f}%` |"
        ),
        (
            f"| **Après — QLoRA fine-tuné** | `{after_summary.valid_json_rate*100:.1f}%` ({after_summary.valid_json_count}/{after_summary.num_examples}) | "
            f"`{after_summary.field_metrics['lieu']['f1']:.4f}` | `{after_summary.field_metrics['duree']['f1']:.4f}` | "
            f"`{after_summary.field_metrics['interets']['f1']:.4f}` | `{after_summary.field_metrics['mobilite']['f1']:.4f}` | "
            f"**`{after_summary.macro_f1_4_fields:.4f}`** | `{after_summary.exact_match_all_fields_rate*100:.1f}%` |"
        ),
        (
            f"| **Gain (Après − Avant)** | `{delta_json:+.1f} pts` | — | — | — | — | **`{delta_f1:+.4f}`** | — |"
        ),
        "",
    ]
    if training_time_sec is not None:
        lines.append(f"- Durée d'entraînement QLoRA sur GPU gratuit (`C2`) : **{training_time_sec:.1f} s**.")
    lines.append("- Les 50 exemples de test ont été rédigés/annotés à la main et strictement exclus de l'entraînement et de la validation.")
    return "\n".join(lines) + "\n"
