"""Tests unitaires et d'intégration — Tâche 08 : Schéma JSON F5, Dataset 300 train / 50 val & Anti-fuite."""

from __future__ import annotations

import pytest

from src.core.config import PROJECT_ROOT
from src.nlp.schema import (
    VisitDatasetExample,
    VisitPreferences,
    check_no_split_overlap,
    load_jsonl_dataset,
    parse_visit_preferences_json,
)


def test_f5_visit_preferences_schema_and_json_parser() -> None:
    """Vérifie la validation stricte du schéma F5 et le parseur sur sortie LLM avec bloc markdown."""
    raw_llm = """Voici l'extraction demandée :
```json
{
  "lieu": "Médersa Bou Inania",
  "duree": 180,
  "interets": ["médersas", "architecture"],
  "mobilite": "marche lentement"
}
```
"""
    parsed, err = parse_visit_preferences_json(raw_llm)
    assert err is None
    assert parsed is not None
    assert parsed.lieu == "Médersa Bou Inania"
    assert parsed.duree == 180
    assert parsed.interets == ["architecture", "medersas"]
    assert parsed.mobilite == "lente"

    # Clé obligatoire manquante -> rejet explicite
    bad_parsed, bad_err = parse_visit_preferences_json('{"lieu": "Fès", "duree": 60}')
    assert bad_parsed is None
    assert bad_err is not None and "manquantes" in bad_err


def test_generated_train_300_and_val_50_datasets_are_valid_and_disjoint() -> None:
    """Vérifie les volumes exacts (300 train, 50 val), 100 % schéma F5 valide et zéro doublon."""
    nlp_dir = PROJECT_ROOT / "data" / "nlp"
    train_ex = load_jsonl_dataset(nlp_dir / "train.jsonl")
    val_ex = load_jsonl_dataset(nlp_dir / "val.jsonl")

    assert len(train_ex) == 300
    assert len(val_ex) == 50
    assert all(ex.split == "train" for ex in train_ex)
    assert all(ex.split == "val" for ex in val_ex)

    # Diversité minimale : présence de valeurs null (pour tester F11) et des 3 mobilités
    train_mobs = {ex.target.mobilite for ex in train_ex}
    assert {None, "normale", "lente", "pmr"}.issubset(train_mobs)
    assert any(ex.target.duree is None for ex in train_ex)
    assert any(ex.target.lieu is None for ex in train_ex)

    audit = check_no_split_overlap(train_ex, val_ex)
    assert audit["valid"] is True


def test_overlap_checker_blocks_duplicate_between_train_and_test() -> None:
    """Vérifie que l'auditeur bloque toute fuite si un exemple de test copie un exemple de train."""
    nlp_dir = PROJECT_ROOT / "data" / "nlp"
    train_ex = load_jsonl_dataset(nlp_dir / "train.jsonl")
    val_ex = load_jsonl_dataset(nlp_dir / "val.jsonl")

    leaked_test = [
        VisitDatasetExample(
            example_id="te_leak",
            split="test",
            author_type="manual_human",
            message=train_ex[0].message,
            target=train_ex[0].target,
        )
    ]
    with pytest.raises(AssertionError, match="Message dupliqué"):
        check_no_split_overlap(train_ex, val_ex, leaked_test)
