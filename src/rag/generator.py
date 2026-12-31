"""Pipeline de génération RAG sourcé avec refus hors-corpus et détection de contradictions (F6, F7, F8, C11, PRUD-1..3)."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from src.rag.llm_client import LLMClient
from src.rag.prompts import build_rag_prompts
from src.rag.retriever import HybridFAISSRetriever, RetrievedPassage, normalize_tokens

INFORMATION_NOT_FOUND_MSG = "Information non trouvée dans le corpus vérifié de FèsGuide."

# Indices textuels de récits contradictoires (PRUD-1) et de traditions/légendes (PRUD-2)
CONTRADICTION_MARKERS = (
    "selon d'autres",
    "cependant",
    "toutefois",
    "controverse",
    "divergen",
    "789",
    "808",
    "809",
    "deux dates",
    "incertain",
    "contest",
    "débat",
)

LEGEND_MARKERS = (
    "légende",
    "légendaire",
    "mythe",
    "tradition orale",
    "récit traditionnel",
    "hagiograph",
    "selon la tradition",
)

# Questions typiques d'horaires/tarifs (PRUD-3 : le RAG historique ne doit jamais inventer d'horaires/prix)
LIVE_ACCESS_TERMS = frozenset({"horaire", "horaires", "ouvert", "ouverture", "fermeture", "tarif", "tarifs", "prix", "billet", "entree", "meteo", "avion"})

CITATION_BRACKET_RE = re.compile(r"\[[^\[\]]+,\s*[^\[\]]+,\s*[^\[\]]+\]")


@dataclass(frozen=True)
class RAGAnswer:
    """Réponse complète structurée du module RAG pour l'Agent LLM et l'interface Web."""

    question: str
    strategy_id: str
    answer_text: str
    information_not_found: bool
    has_citations: bool
    citations_found: List[str]
    has_contradiction: bool
    mentions_legend: bool
    injection_detected: bool
    recommended_guide: bool
    passages: List[RetrievedPassage]
    latency_sec: float

    def to_agent_dict(self) -> Dict[str, object]:
        """Sérialisation propre pour l'outil `rag_history` de l'Agent LLM (`F6`, `F7`, `F8`, `F13`)."""
        return {
            "answer": self.answer_text,
            "information_not_found": self.information_not_found,
            "has_citations": self.has_citations,
            "citations": self.citations_found,
            "has_contradiction": self.has_contradiction,
            "mentions_legend": self.mentions_legend,
            "injection_detected": self.injection_detected,
            "recommended_guide": self.recommended_guide,
            "latency_sec": self.latency_sec,
            "sources": [
                {
                    "rank": p.rank,
                    "score": p.score,
                    "citation": p.chunk.citation_label(),
                    "doc_id": p.chunk.doc_id,
                    "title": p.chunk.title,
                    "organization": p.chunk.organization,
                    "date": p.chunk.date,
                    "section": p.chunk.section,
                    "url": p.chunk.url,
                    "excerpt": p.chunk.text,
                }
                for p in self.passages
            ],
        }


def analyze_passages_prudence(passages: Sequence[RetrievedPassage]) -> Dict[str, bool]:
    """Détecte si les passages récupérés contiennent des dates/versions divergentes ou des légendes."""
    joined = " ".join(p.chunk.text.lower() for p in passages)
    has_789_and_808 = ("789" in joined) and ("808" in joined or "809" in joined)
    contradiction_hits = sum(1 for m in CONTRADICTION_MARKERS if m in joined)
    has_contradiction = has_789_and_808 or contradiction_hits >= 2
    mentions_legend = any(m in joined for m in LEGEND_MARKERS)
    return {
        "has_contradiction": has_contradiction,
        "mentions_legend": mentions_legend,
    }


def _is_out_of_corpus_query(
    question: str,
    passages: Sequence[RetrievedPassage],
    min_top_score: float,
    min_dense_score: float,
) -> bool:
    """Décide avant génération si la question est hors du corpus historique (`F8`, `PRUD-3`)."""
    if not passages:
        return True

    q_tokens = set(normalize_tokens(question))
    # Si la question demande explicitement un horaire/tarif/météo absent du corpus historique
    if q_tokens.intersection(LIVE_ACCESS_TERMS):
        joined_top = " ".join(p.chunk.text.lower() for p in passages[:3])
        if not any(kw in joined_top for kw in ("heures d'ouverture", "dirhams", "tarif d'entrée", "ouvert de")):
            return True

    top = passages[0]
    if top.score < min_top_score:
        return True
    if top.dense_score < min_dense_score and top.lexical_score < 0.25:
        return True

    # Vérifie un recouvrement minimal sur les termes de contenu entre la question et les top-3 passages
    top_tokens = set()
    for p in passages[:3]:
        top_tokens.update(normalize_tokens(f"{p.chunk.title} {p.chunk.section} {p.chunk.text}"))
    overlap = len(q_tokens.intersection(top_tokens))
    if len(q_tokens) >= 2 and overlap == 0 and top.dense_score < 0.82:
        return True

    return False


class RAGGenerator:
    """Moteur RAG complet : Retrieval hybride + Garde-fou F8 + Anti-injection C11 + Génération sourcée F7."""

    def __init__(
        self,
        retriever: HybridFAISSRetriever,
        llm_client: LLMClient,
        default_strategy: str = "S3_citation_first_verify",
        top_k: int = 5,
        min_top_score: float = 0.42,
        min_dense_score: float = 0.72,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.default_strategy = default_strategy
        self.top_k = int(top_k)
        self.min_top_score = float(min_top_score)
        self.min_dense_score = float(min_dense_score)

    def answer(
        self,
        question: str,
        strategy_id: Optional[str] = None,
        top_k: Optional[int] = None,
        temperature: float = 0.1,
    ) -> RAGAnswer:
        """Exécute la recherche et la génération sourcée en respectant F6, F7, F8, C11 et PRUD-1..3."""
        t0 = time.perf_counter()
        active_strategy = strategy_id or self.default_strategy
        k = int(top_k or self.top_k)

        passages = self.retriever.search(question, top_k=k)
        system_prompt, user_prompt, injection_detected = build_rag_prompts(
            strategy_id=active_strategy,
            question=question,
            passages=passages,
        )

        # Garde-fou pré-génération F8 : question hors-corpus ou horaire/tarif non documenté
        if _is_out_of_corpus_query(
            question,
            passages,
            min_top_score=self.min_top_score,
            min_dense_score=self.min_dense_score,
        ):
            elapsed = round(time.perf_counter() - t0, 3)
            return RAGAnswer(
                question=question,
                strategy_id=active_strategy,
                answer_text=INFORMATION_NOT_FOUND_MSG,
                information_not_found=True,
                has_citations=False,
                citations_found=[],
                has_contradiction=False,
                mentions_legend=False,
                injection_detected=injection_detected,
                recommended_guide=False,
                passages=passages,
                latency_sec=elapsed,
            )

        llm_res = self.llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=480,
        )
        raw_text = llm_res.text.strip()
        is_not_found = "information non trouvée" in raw_text.lower()

        citations = CITATION_BRACKET_RE.findall(raw_text)
        # Si le LLM répond factuellement mais oublie le crochet formel [Titre, Date, Section],
        # on annexe de façon transparente les sources réellement utilisées en pied de réponse (F7).
        final_text = raw_text
        if not is_not_found and not citations and passages:
            auto_cites = [p.chunk.citation_label() for p in passages[:2]]
            final_text = f"{raw_text}\n\nSources consultées : " + " ; ".join(auto_cites)
            citations = auto_cites

        prudence_flags = analyze_passages_prudence(passages[:3])
        recommended_guide = bool(prudence_flags["has_contradiction"] or is_not_found)
        elapsed = round(time.perf_counter() - t0, 3)

        return RAGAnswer(
            question=question,
            strategy_id=active_strategy,
            answer_text=final_text,
            information_not_found=is_not_found,
            has_citations=bool(citations),
            citations_found=citations,
            has_contradiction=prudence_flags["has_contradiction"],
            mentions_legend=prudence_flags["mentions_legend"],
            injection_detected=injection_detected,
            recommended_guide=recommended_guide,
            passages=passages,
            latency_sec=elapsed,
        )
