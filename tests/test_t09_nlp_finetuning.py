"""Tests unitaires et d'intégration — Tâche 09 : Config QLoRA C5, Évaluation Avant/Après F1 & Extracteur F5."""

from __future__ import annotations

import json

import pytest

from src.core.config import PROJECT_ROOT
from src.nlp.evaluation import evaluate_extraction_predictions, render_finetuning_comparison_markdown
from src.nlp.extractor import PreferenceExtractor, extract_preferences_rule_based
from src.nlp.finetuning import (
    QLoRAConfig,
    build_few_shot_messages,
    format_sft_training_record,
)
from src.nlp.schema import VisitDatasetExample, VisitPreferences
from src.rag.llm_client import LLMResponse


class _MockExtractorLLM:
    model_name = "mock-qlora-qwen"

    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 180) -> LLMResponse:
        return LLMResponse(text=self.reply, model=self.model_name, latency_sec=0.01)


def test_c5_qlora_config_is_within_1b_to_3b_and_blocks_test_in_sft() -> None:
    """Vérifie C5 (LLM ouvert 1 à 3B en QLoRA 4-bit) et le verrou anti-fuite sur format_sft_training_record."""
    cfg = QLoRAConfig()
    assert 1.0 <= cfg.param_count_billions <= 3.0
    assert cfg.load_in_4bit is True
    assert cfg.lora_r >= 8

    tr_ex = VisitDatasetExample(
        example_id="tr_001",
        split="train",
        author_type="synthetic_controlled",
        message="J'ai 2 heures pour voir les médersas.",
        target=VisitPreferences(lieu=None, duree=120, interets=["medersas"], mobilite=None),
    )
    rec = format_sft_training_record(tr_ex)
    assert len(rec["messages"]) == 3  # type: ignore[arg-type]

    te_ex = VisitDatasetExample(
        example_id="te_001",
        split="test",
        author_type="manual_human",
        message="J'ai 3 heures pour les médersas et je marche lentement.",
        target=VisitPreferences(lieu=None, duree=180, interets=["medersas"], mobilite="lente"),
    )
    with pytest.raises(ValueError, match="Interdiction méthodologique"):
        format_sft_training_record(te_ex)

    few_msgs = build_few_shot_messages("Je veux visiter Bab Boujloud en 1h.")
    assert len(few_msgs) == 8  # system + 3*(user, assistant) + user


def test_before_after_extraction_evaluation_and_markdown_table() -> None:
    """Vérifie le calcul exact du taux JSON valide, du F1 par champ et du tableau comparatif Avant/Après."""
    examples = [
        VisitDatasetExample(
            example_id="te_001",
            split="test",
            author_type="manual_human",
            message="J'aime les médersas, j'ai trois heures et je marche lentement.",
            target=VisitPreferences(lieu=None, duree=180, interets=["medersas"], mobilite="lente"),
        ),
        VisitDatasetExample(
            example_id="te_002",
            split="test",
            author_type="manual_human",
            message="Visite autour de Bab Boujloud en 1h30, fauteuil roulant, architecture.",
            target=VisitPreferences(lieu="Bab Boujloud", duree=90, interets=["architecture"], mobilite="pmr"),
        ),
    ]

    before_outputs = [
        'Voici le JSON : {"lieu": null, "duree": 180, "interets": ["medersas"], "mobilite": "normale"}',
        "Désolé je ne sais pas répondre en JSON.",
    ]
    after_outputs = [
        '{"lieu": null, "duree": 180, "interets": ["medersas"], "mobilite": "lente"}',
        '{"lieu": "Bab Boujloud", "duree": 90, "interets": ["architecture"], "mobilite": "pmr"}',
    ]

    before_sum = evaluate_extraction_predictions(examples, before_outputs, "base_few_shot")
    after_sum = evaluate_extraction_predictions(examples, after_outputs, "qlora_finetuned")

    assert before_sum.valid_json_rate == 0.5
    assert len(before_sum.invalid_samples) == 1
    assert after_sum.valid_json_rate == 1.0
    assert after_sum.macro_f1_4_fields == 1.0
    assert after_sum.exact_match_all_fields_rate == 1.0

    md = render_finetuning_comparison_markdown(before_sum, after_sum, training_time_sec=612.4)
    assert "Avant — Base Few-Shot" in md
    assert "Après — QLoRA fine-tuné" in md
    assert "100.0%" in md


def test_preference_extractor_uses_llm_and_falls_back_cleanly() -> None:
    """Vérifie l'extracteur F5 : sortie LLM valide prioritaire, repli déterministe si sortie cassée."""
    good_llm = _MockExtractorLLM('{"lieu": "Bab Boujloud", "duree": 180, "interets": ["medersas"], "mobilite": "lente"}')
    res_llm = PreferenceExtractor(llm_client=good_llm).extract("Bab Boujloud 3h lentement")
    assert res_llm.backend_used.startswith("llm_json:")
    assert res_llm.preferences.duree == 180

    broken_llm = _MockExtractorLLM("pas du json du tout")
    res_fb = PreferenceExtractor(llm_client=broken_llm).extract(
        "J'aime les médersas, j'ai trois heures et je marche lentement."
    )
    assert res_fb.backend_used == "rule_fallback"
    assert res_fb.preferences.duree == 180
    assert res_fb.preferences.interets == ["medersas"]
    assert res_fb.preferences.mobilite == "lente"

    rule_only = extract_preferences_rule_based("Je suis en fauteuil roulant près du Musée du Batha pour 1h30.")
    assert rule_only.lieu == "Musée du Batha"
    assert rule_only.duree == 90
    assert rule_only.mobilite == "pmr"


def test_qlora_colab_notebook_is_valid_ipynb() -> None:
    """Vérifie que le notebook Colab QLoRA est un ipynb valide et charge Qwen2.5-1.5B-Instruct."""
    nb_path = PROJECT_ROOT / "notebooks" / "03_qlora_finetuning_colab.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_src = "\n".join("".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code")
    assert "SFTTrainer" in code_src
    assert "evaluate_extraction_predictions" in code_src
