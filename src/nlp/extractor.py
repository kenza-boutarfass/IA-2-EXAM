"""Extracteur de souhaits de visite F5 unifié (Adaptateur QLoRA PEFT, Ollama Few-Shot ou repli déterministe).

Utilisé directement par l'outil `extract_preferences` de l'Agent LLM (Tâche 11).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.nlp.finetuning import EXTRACTION_SYSTEM_PROMPT, FEW_SHOT_DEMOS
from src.nlp.schema import VisitPreferences, parse_visit_preferences_json
from src.rag.llm_client import LLMClient, LLMUnavailableError

# Règles lexicales de secours si aucun serveur LLM/adaptateur n'est chargé (tests unitaires / mode dégradé)
_KNOWN_PLACES_RULES: List[tuple[str, str]] = [
    ("bou inania", "Médersa Bou Inania"),
    ("quaraouiyine", "Université Al Quaraouiyine"),
    ("karaouine", "Université Al Quaraouiyine"),
    ("bab boujloud", "Bab Boujloud"),
    ("bou jeloud", "Bab Boujloud"),
    ("attarine", "Médersa Attarine"),
    ("nejjarine", "Fondouk el-Nejjarine"),
    ("chouara", "Tanneries Chouara"),
    ("tannerie", "Tanneries Chouara"),
    ("batha", "Musée du Batha"),
    ("mellah", "Mellah de Fès"),
    ("borj nord", "Borj Nord"),
    ("jnan sbil", "Jardin Jnan Sbil"),
    ("fes el-bali", "Fès el-Bali"),
    ("palais royal", "Palais royal (Dar al-Makhzen)"),
    ("makhzen", "Palais royal (Dar al-Makhzen)"),
    ("seffarine", "Place Seffarine"),
    ("moulay idriss", "Mausolée de Moulay Idriss II"),
]

_WORD_HOURS: Dict[str, int] = {
    "une": 60,
    "deux": 120,
    "trois": 180,
    "quatre": 240,
    "cinq": 300,
    "six": 360,
    "sept": 420,
    "huit": 480,
}


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def extract_preferences_rule_based(message: str) -> VisitPreferences:
    """Extracteur déterministe léger servant de repli sûr si le LLM renvoie un JSON malformé."""
    folded = _fold(message)

    # 1. Lieu
    lieu: Optional[str] = None
    for kw, canonical in _KNOWN_PLACES_RULES:
        if kw in folded:
            lieu = canonical
            break

    # 2. Durée en minutes
    duree: Optional[int] = None
    m_hm = re.search(r"\b(\d+)\s*h\s*(\d{1,2})?\b", folded)
    m_heures = re.search(r"\b(\d+)\s*heures?\b", folded)
    m_min = re.search(r"\b(\d+)\s*(?:min|minutes?)\b", folded)
    if m_hm:
        h = int(m_hm.group(1))
        mins = int(m_hm.group(2)) if m_hm.group(2) else 0
        duree = h * 60 + mins
    elif m_heures:
        duree = int(m_heures.group(1)) * 60
        if "demie" in folded or "et demi" in folded:
            duree += 30
    elif m_min:
        duree = int(m_min.group(1))
    elif "demi-journee" in folded or "demi journee" in folded:
        duree = 240
    elif "journee" in folded:
        duree = 480
    else:
        for word, mins_val in _WORD_HOURS.items():
            if re.search(rf"\b{word}\s+heures?\b", folded):
                duree = mins_val + (30 if ("demie" in folded or "et demi" in folded) else 0)
                break

    # 3. Intérêts (utilisation de frontières de mots et distinction explicite marché vs verbe marcher)
    raw_lower = message.lower()
    interest_patterns = {
        "medersas": (r"\bmedersas?\b", r"\bmadrasas?\b", r"\becoles?\s+coraniques?\b"),
        "architecture": (r"\barchitecture\b", r"\bzellige\b", r"\bcolonnes?\b", r"\bvoutes?\b", r"\bdomes?\b", r"\bportes?\b"),
        "musees": (r"\bmusees?\b", r"\bbatha\b", r"\bcollections?\b"),
        "artisanat": (r"\bartisan(?:at|s)?\b", r"\btanneries?\b", r"\bcuir\b", r"\bbois\b", r"\bpoterie\b"),
        "souks": (r"\bsouks?\b", r"\bepices?\b"),
        "mosquees": (r"\bmosquees?\b", r"\bsanctuaires?\b", r"\bquaraouiyine\b", r"\bmausolees?\b"),
        "jardins": (r"\bjardins?\b", r"\bparcs?\b", r"\bverdure\b", r"\bjnan\b"),
        "histoire": (r"\bhistoire\b", r"\bhistoriques?\b", r"\bdynasties?\b", r"\bpatrimoine\b"),
        "patrimoine_juif": (r"\bmellah\b", r"\bsynagogues?\b", r"\bjuifs?\b", r"\bjuives?\b", r"\bjudeo\b"),
        "panoramas": (r"\bpanoramas?\b", r"\bpanoramiques?\b", r"\bborj\b", r"\bforts?\b", r"\bterrasses?\b"),
    }
    interets: List[str] = []
    for cat, patterns in interest_patterns.items():
        if any(re.search(pat, folded) for pat in patterns):
            interets.append(cat)
    if re.search(r"\bmarch[ée]s?\b", raw_lower) and "marché" in raw_lower and "souks" not in interets:
        interets.append("souks")

    # 4. Mobilité
    mobilite: Optional[str] = None
    if any(k in folded for k in ("fauteuil", "pmr", "mobilite reduite", "sans escalier", "sans marches")):
        mobilite = "pmr"
    elif any(k in folded for k in ("lentement", "lente", "doucement", "calme", "pauses", "age", "mal a marcher")):
        mobilite = "lente"
    elif any(k in folded for k in ("normalement", "bon marcheur", "marche classique", "aucun souci")):
        mobilite = "normale"

    if duree is not None and not (15 <= duree <= 1440):
        duree = None

    return VisitPreferences(lieu=lieu, duree=duree, interets=interets, mobilite=mobilite)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ExtractionResult:
    """Sortie structurée de l'extracteur F5 pour l'Agent LLM."""

    preferences: VisitPreferences
    backend_used: str  # "llm_json" ou "rule_fallback"
    raw_llm_output: Optional[str] = None


class PreferenceExtractor:
    """Orchestre l'extraction F5 via LLM (QLoRA / Ollama) avec validation Pydantic et repli sûr."""

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client

    def extract(self, message: str) -> ExtractionResult:
        """Extrait un `VisitPreferences` garanti valide à 100 % au format F5."""
        if self.llm_client is not None:
            demos_txt = "\n".join(
                f"Exemple entrée : {inp}\nExemple JSON : {out}" for inp, out in FEW_SHOT_DEMOS
            )
            user_prompt = f"{demos_txt}\n\nMessage visiteur à extraire :\n{message}\nJSON :"
            try:
                resp = self.llm_client.generate(
                    system_prompt=EXTRACTION_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_tokens=180,
                )
                parsed, err = parse_visit_preferences_json(resp.text)
                if parsed is not None and err is None:
                    return ExtractionResult(
                        preferences=parsed,
                        backend_used=f"llm_json:{self.llm_client.model_name}",
                        raw_llm_output=resp.text,
                    )
            except LLMUnavailableError:
                pass

        return ExtractionResult(
            preferences=extract_preferences_rule_based(message),
            backend_used="rule_fallback",
            raw_llm_output=None,
        )
