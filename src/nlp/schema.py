"""Schéma Pydantic strict et métriques d'extraction des souhaits de visite (Exigence F5 & Évaluation Fine-tuning).

Contrat JSON obligatoire (Cahier des charges p. 2, F5) :
{
  "lieu": string | null,
  "duree": int (en minutes) | null,
  "interets": [string, ...],
  "mobilite": "normale" | "lente" | "pmr" | null
}
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field, field_validator

ALLOWED_INTERESTS: Tuple[str, ...] = (
    "medersas",
    "architecture",
    "musees",
    "artisanat",
    "souks",
    "mosquees",
    "jardins",
    "histoire",
    "patrimoine_juif",
    "panoramas",
)

ALLOWED_MOBILITY = ("normale", "lente", "pmr")

INTEREST_SYNONYMS: Dict[str, str] = {
    "medersa": "medersas",
    "medersas": "medersas",
    "madrasa": "medersas",
    "ecole coranique": "medersas",
    "architecture": "architecture",
    "monuments": "architecture",
    "zellige": "architecture",
    "portes": "architecture",
    "musee": "musees",
    "musees": "musees",
    "culture": "musees",
    "artisanat": "artisanat",
    "tanneries": "artisanat",
    "cuir": "artisanat",
    "bois": "artisanat",
    "poterie": "artisanat",
    "souk": "souks",
    "souks": "souks",
    "marche": "souks",
    "epices": "souks",
    "mosquee": "mosquees",
    "mosquees": "mosquees",
    "sanctuaire": "mosquees",
    "jardin": "jardins",
    "jardins": "jardins",
    "parc": "jardins",
    "nature": "jardins",
    "histoire": "histoire",
    "patrimoine": "histoire",
    "mellah": "patrimoine_juif",
    "synagogue": "patrimoine_juif",
    "patrimoine_juif": "patrimoine_juif",
    "patrimoine juif": "patrimoine_juif",
    "panorama": "panoramas",
    "panoramas": "panoramas",
    "vue": "panoramas",
    "terrasse": "panoramas",
    "fort": "panoramas",
}


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower().strip()


class VisitPreferences(BaseModel):
    """Souhaits structurés d'un visiteur de Fès (`F5`)."""

    lieu: Optional[str] = Field(default=None, description="Lieu ou quartier mentionné, ou null si non précisé.")
    duree: Optional[int] = Field(default=None, ge=15, le=1440, description="Durée souhaitée en minutes, ou null.")
    interets: List[str] = Field(default_factory=list, description="Liste normalisée des centres d'intérêt.")
    mobilite: Optional[Literal["normale", "lente", "pmr"]] = Field(
        default=None,
        description="Rythme/contrainte de marche : 'normale', 'lente', 'pmr' ou null si non précisé.",
    )

    @field_validator("lieu", mode="before")
    @classmethod
    def clean_lieu(cls, v: object) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        return s if s and s.lower() not in {"null", "none", "aucun"} else None

    @field_validator("mobilite", mode="before")
    @classmethod
    def normalize_mobilite(cls, v: object) -> Optional[str]:
        if v is None:
            return None
        folded = _fold(str(v))
        if not folded or folded in {"null", "none", "non precise", "non precisee"}:
            return None
        if folded in {"normale", "normal", "standard", "rapide", "bonne"}:
            return "normale"
        if folded in {"lente", "lent", "douce", "calme", "tranquille", "marche lentement"}:
            return "lente"
        if folded in {"pmr", "fauteuil", "fauteuil roulant", "mobilite reduite", "reduite", "sans escaliers"}:
            return "pmr"
        raise ValueError(f"Mobilité non reconnue : {v!r}. Attendu : {ALLOWED_MOBILITY} ou null.")

    @field_validator("interets", mode="before")
    @classmethod
    def normalize_interets(cls, v: object) -> List[str]:
        if v is None:
            return []
        if isinstance(v, str):
            items = [x.strip() for x in re.split(r"[,;/]", v) if x.strip()]
        elif isinstance(v, list):
            items = [str(x).strip() for x in v if str(x).strip()]
        else:
            raise ValueError("`interets` doit être une liste de chaînes.")

        normalized: List[str] = []
        for raw in items:
            key = _fold(raw)
            mapped = INTEREST_SYNONYMS.get(key)
            if mapped is None:
                raise ValueError(f"Intérêt non reconnu : {raw!r}. Catégories valides : {ALLOWED_INTERESTS}")
            if mapped not in normalized:
                normalized.append(mapped)
        return sorted(normalized)

    def to_canonical_json(self) -> str:
        """Sérialise au format JSON compact canonique utilisé comme cible du fine-tuning QLoRA."""
        return json.dumps(self.model_dump(), ensure_ascii=False)


class VisitDatasetExample(BaseModel):
    """Un exemple annoté `(message, target)` dans `train.jsonl`, `val.jsonl` ou `test_manual.jsonl`."""

    example_id: str
    split: Literal["train", "val", "test"]
    author_type: Literal["synthetic_controlled", "manual_human"]
    message: str = Field(min_length=5)
    target: VisitPreferences


def extract_json_object_str(raw_text: str) -> str:
    """Extrait le premier objet JSON `{...}` d'une sortie brute de LLM (gère les blocs ```json)."""
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return cleaned


def parse_visit_preferences_json(raw_text: str) -> Tuple[Optional[VisitPreferences], Optional[str]]:
    """Valide une sortie LLM brute contre le schéma `VisitPreferences` (`F5`).

    Retourne `(VisitPreferences, None)` si valide, sinon `(None, raison_erreur)`.
    """
    candidate = extract_json_object_str(raw_text)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"JSON invalide : {exc}"
    if not isinstance(data, dict):
        return None, "Le JSON extrait n'est pas un objet dictionnaire."
    required_keys = {"lieu", "duree", "interets", "mobilite"}
    missing = required_keys - set(data.keys())
    if missing:
        return None, f"Clés obligatoires F5 manquantes : {sorted(missing)}"
    try:
        parsed = VisitPreferences.model_validate(data)
    except Exception as exc:
        return None, f"Schéma F5 invalide : {exc}"
    return parsed, None


def load_jsonl_dataset(path: Path) -> List[VisitDatasetExample]:
    """Charge et valide chaque ligne d'un fichier `.jsonl` d'extraction `F5`."""
    if not path.exists():
        raise FileNotFoundError(f"Fichier dataset NLP introuvable : {path}")
    examples: List[VisitDatasetExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                examples.append(VisitDatasetExample.model_validate(obj))
            except Exception as exc:
                raise ValueError(f"Erreur de validation ligne {line_no} dans {path.name} : {exc}") from exc
    return examples


def _token_set(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", _fold(text)))


def check_no_split_overlap(
    train_examples: Sequence[VisitDatasetExample],
    val_examples: Sequence[VisitDatasetExample],
    test_examples: Sequence[VisitDatasetExample] = (),
    jaccard_threshold: float = 0.85,
) -> Dict[str, object]:
    """Vérifie qu'il n'y a aucun doublon exact ou quasi-doublon entre `train`, `val` et `test`."""
    buckets = {
        "train": list(train_examples),
        "val": list(val_examples),
        "test": list(test_examples),
    }

    seen_norm: Dict[str, Tuple[str, str]] = {}
    for split_name, items in buckets.items():
        for ex in items:
            norm = " ".join(_fold(ex.message).split())
            if norm in seen_norm:
                prev_split, prev_id = seen_norm[norm]
                raise AssertionError(
                    f"Message dupliqué détecté entre {prev_split}:{prev_id} et {split_name}:{ex.example_id}"
                )
            seen_norm[norm] = (split_name, ex.example_id)

    # Contrôle Jaccard strict entre test et (train U val) pour garantir l'indépendance du jeu manuel
    ref_pool = [(ex.split, ex.example_id, _token_set(ex.message)) for ex in list(train_examples) + list(val_examples)]
    for t_ex in test_examples:
        t_toks = _token_set(t_ex.message)
        if not t_toks:
            continue
        for r_split, r_id, r_toks in ref_pool:
            inter = len(t_toks & r_toks)
            union = len(t_toks | r_toks)
            jacc = inter / float(union) if union else 0.0
            if jacc >= jaccard_threshold:
                raise AssertionError(
                    f"Proximité trop forte (Jaccard={jacc:.2f}) entre test:{t_ex.example_id} et {r_split}:{r_id}"
                )

    return {
        "valid": True,
        "counts": {k: len(v) for k, v in buckets.items()},
    }
