"""Outil CLI interactif pour écrire et annoter à la main les 50 exemples de test F5 (Cahier des charges p. 2).

Usage :
    .\.venv\Scripts\python.exe scripts\annotate_manual_test_50.py

Fonctionnalités :
- Reprend automatiquement là où vous vous êtes arrêté (`data/nlp/test_manual.jsonl`).
- Valide en temps réel votre annotation via Pydantic (`VisitPreferences`).
- Vérifie immédiatement qu'il n'y a aucun doublon avec `train.jsonl` ou `val.jsonl`.
- Permet de quitter proprement à tout moment en tapant `q` (sauvegarde ligne par ligne).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.schema import (
    ALLOWED_INTERESTS,
    ALLOWED_MOBILITY,
    VisitDatasetExample,
    VisitPreferences,
    check_no_split_overlap,
    load_jsonl_dataset,
)


def main() -> None:
    nlp_dir = PROJECT_ROOT / "data" / "nlp"
    train_ex = load_jsonl_dataset(nlp_dir / "train.jsonl")
    val_ex = load_jsonl_dataset(nlp_dir / "val.jsonl")
    test_path = nlp_dir / "test_manual.jsonl"

    existing_test = load_jsonl_dataset(test_path) if test_path.exists() else []
    print(f"=== Annotation manuelle du jeu de test F5 ({len(existing_test)} / 50 déjà enregistrés) ===")
    print(f"Catégories d'intérêts valides : {', '.join(ALLOWED_INTERESTS)}")
    print(f"Mobilités valides             : {', '.join(ALLOWED_MOBILITY)} (ou Entrée pour null)")
    print("Tapez 'q' comme message pour sauvegarder et quitter à tout moment.\n")

    while len(existing_test) < 50:
        idx = len(existing_test) + 1
        print(f"--- Exemple manuel {idx} / 50 ---")
        msg = input("Message visiteur en français : ").strip()
        if msg.lower() == "q":
            break
        if len(msg) < 5:
            print("Message trop court, réessayez.\n")
            continue

        lieu_raw = input("  lieu (Entrée si null) : ").strip()
        duree_raw = input("  duree en minutes ex. 180 (Entrée si null) : ").strip()
        interets_raw = input("  interets séparés par virgule (Entrée si vide) : ").strip()
        mob_raw = input("  mobilite [normale|lente|pmr] (Entrée si null) : ").strip()

        try:
            duree_val = int(duree_raw) if duree_raw else None
            prefs = VisitPreferences(
                lieu=lieu_raw or None,
                duree=duree_val,
                interets=interets_raw,  # type: ignore[arg-type]
                mobilite=mob_raw or None,  # type: ignore[arg-type]
            )
            candidate = VisitDatasetExample(
                example_id=f"te_{idx:03d}",
                split="test",
                author_type="manual_human",
                message=msg,
                target=prefs,
            )
            check_no_split_overlap(train_ex, val_ex, existing_test + [candidate])
        except Exception as exc:
            print(f"  [ERREUR DE VALIDATION] {exc}\n")
            continue

        with test_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(candidate.model_dump(), ensure_ascii=False) + "\n")
        existing_test.append(candidate)
        print(f"  [OK] Enregistré : {prefs.to_canonical_json()}\n")

    print(f"Terminé : {len(existing_test)} / 50 exemples manuels dans {test_path}")


if __name__ == "__main__":
    main()
