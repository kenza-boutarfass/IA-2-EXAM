"""Évaluation rigoureuse de la recherche documentaire RAG (Section 5 : 40 questions, Rappel@5 >= 0,80)."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from src.rag.retriever import HybridFAISSRetriever, RetrievedPassage


def _fold_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


@dataclass(frozen=True)
class RetrievalEvalQuestion:
    """Question annotée avec document(s) et passage(s) attendus."""

    question_id: str
    question: str
    expected_doc_ids: List[str]
    expected_keywords: List[str]


def load_retrieval_eval_questions(json_path: Path) -> List[RetrievalEvalQuestion]:
    if not json_path.exists():
        raise FileNotFoundError(f"Jeu d'évaluation retrieval introuvable : {json_path}")
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    return [
        RetrievalEvalQuestion(
            question_id=item["question_id"],
            question=item["question"],
            expected_doc_ids=list(item["expected_doc_ids"]),
            expected_keywords=list(item["expected_keywords"]),
        )
        for item in raw
    ]


def passage_matches_expected(passage: RetrievedPassage, item: RetrievalEvalQuestion) -> bool:
    """Un passage est considéré pertinent s'il appartient au bon document ET contient un indice attendu."""
    if passage.chunk.doc_id not in item.expected_doc_ids:
        return False
    if not item.expected_keywords:
        return True
    folded = _fold_text(f"{passage.chunk.title} {passage.chunk.section} {passage.chunk.text}")
    return any(_fold_text(kw) in folded for kw in item.expected_keywords)


def evaluate_retrieval_recall_at_k(
    retriever: HybridFAISSRetriever,
    questions: Sequence[RetrievalEvalQuestion],
    k: int = 5,
) -> Dict[str, object]:
    """Calcule Rappel@1, Rappel@3, Rappel@5 et MRR@5 sur les questions annotées."""
    if not questions:
        raise ValueError("La liste des questions d'évaluation est vide.")

    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_k = 0
    mrr_sum = 0.0
    details: List[Dict[str, object]] = []

    for item in questions:
        retrieved = retriever.search(item.question, top_k=k)
        first_hit_rank = None
        for r in retrieved:
            if passage_matches_expected(r, item):
                first_hit_rank = r.rank
                break

        hit_k = first_hit_rank is not None
        if hit_k:
            hits_at_k += 1
            mrr_sum += 1.0 / float(first_hit_rank)
            if first_hit_rank == 1:
                hits_at_1 += 1
            if first_hit_rank <= 3:
                hits_at_3 += 1

        details.append(
            {
                "question_id": item.question_id,
                "question": item.question,
                "expected_doc_ids": item.expected_doc_ids,
                "hit_at_k": hit_k,
                "first_hit_rank": first_hit_rank,
                "retrieved_top_docs": [
                    {
                        "rank": r.rank,
                        "doc_id": r.chunk.doc_id,
                        "section": r.chunk.section,
                        "score": r.score,
                    }
                    for r in retrieved
                ],
            }
        )

    total = len(questions)
    return {
        "num_questions": total,
        "k": k,
        "recall_at_1": round(hits_at_1 / total, 4),
        "recall_at_3": round(hits_at_3 / total, 4),
        f"recall_at_{k}": round(hits_at_k / total, 4),
        f"mrr_at_{k}": round(mrr_sum / total, 4),
        "hits_at_k": hits_at_k,
        "misses_at_k": total - hits_at_k,
        "details": details,
    }
