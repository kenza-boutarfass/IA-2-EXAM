"""Tests unitaires et d'intégration — Tâche 06 : Corpus RAG (>= 20 docs C6), Chunking sourcé & Retrieval FAISS+BM25 (F6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.core.config import PROJECT_ROOT
from src.rag.corpus import (
    DocumentChunk,
    chunk_corpus_documents,
    load_corpus_inventory,
    split_document_into_sections,
)
from src.rag.evaluation import (
    RetrievalEvalQuestion,
    evaluate_retrieval_recall_at_k,
    load_retrieval_eval_questions,
)
from src.rag.retriever import HybridFAISSRetriever


class _DeterministicHashBackend:
    """Backend d'embedding ultra-rapide en mémoire pour tester FAISS+BM25 sans appel réseau."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            bucket = sum(ord(ch) for ch in token) % self.dim
            vec[bucket] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self._embed_one(query).reshape(1, -1).astype(np.float32)


def test_c6_corpus_inventory_has_at_least_20_verified_documents() -> None:
    """Vérifie C6 : >= 20 documents fiables avec titre, organisme, date, URL et licence + fichier texte présent."""
    corpus_dir = PROJECT_ROOT / "data" / "corpus"
    inventory_csv = corpus_dir / "corpus_inventory.csv"
    docs = load_corpus_inventory(inventory_csv)

    assert len(docs) >= 20, f"Contrainte C6 violée : {len(docs)} documents (< 20)."
    doc_ids = [d.doc_id for d in docs]
    assert len(set(doc_ids)) == len(docs), "Doublon de doc_id dans corpus_inventory.csv"

    for doc in docs:
        assert doc.url.startswith("https://")
        assert len(doc.date) >= 4
        assert len(doc.license) >= 3
        txt_file = corpus_dir / doc.local_file
        assert txt_file.exists() and txt_file.stat().st_size > 200


def test_section_splitter_and_chunking_preserve_f7_citation_metadata() -> None:
    """Vérifie que le découpage conserve la section d'origine et génère des citations F7 valides."""
    sample = "Intro sur Fès.\n\n== Histoire ==\nFès fut fondée par les Idrissides.\n\n== Architecture ==\nZellige et cèdre."
    sections = split_document_into_sections(sample)
    assert [sec for sec, _ in sections] == ["Introduction", "Histoire", "Architecture"]

    corpus_dir = PROJECT_ROOT / "data" / "corpus"
    chunks = chunk_corpus_documents(corpus_dir / "corpus_inventory.csv", corpus_dir)
    assert len(chunks) >= 100
    assert all(c.title and c.date and c.section and c.text for c in chunks)
    assert "[" in chunks[0].citation_label() and chunks[0].date in chunks[0].citation_label()


def test_hybrid_faiss_retriever_save_load_and_recall_metric(tmp_path: Path) -> None:
    """Vérifie la recherche hybride FAISS+BM25, la persistance disque et le calcul exact du Rappel@5."""
    chunks = [
        DocumentChunk(
            chunk_id="d1_c001",
            doc_id="doc_bou_inania",
            title="Médersa Bou Inania",
            organization="UNESCO",
            date="2026-01-01",
            section="Architecture",
            url="https://example.org/bou",
            license="CC BY-SA 4.0",
            text="La médersa Bou Inania fut construite par le sultan mérinide Abou Inan Faris entre 1350 et 1355.",
        ),
        DocumentChunk(
            chunk_id="d2_c001",
            doc_id="doc_bab_boujloud",
            title="Bab Boujloud",
            organization="UNESCO",
            date="2026-01-01",
            section="Couleurs",
            url="https://example.org/bab",
            license="CC BY-SA 4.0",
            text="La porte Bab Boujloud est ornée de faïence bleue à l'extérieur et verte à l'intérieur depuis 1913.",
        ),
        DocumentChunk(
            chunk_id="d3_c001",
            doc_id="doc_quaraouiyine",
            title="Université Al Quaraouiyine",
            organization="UNESCO",
            date="2026-01-01",
            section="Fondation",
            url="https://example.org/qara",
            license="CC BY-SA 4.0",
            text="Fatima al-Fihriya fonda la mosquée Al Quaraouiyine en 859 à Fès.",
        ),
    ]
    backend = _DeterministicHashBackend(dim=32)
    retriever = HybridFAISSRetriever.build_from_chunks(chunks, backend=backend)

    store_dir = tmp_path / "vector_store"
    retriever.save(store_dir)
    reloaded = HybridFAISSRetriever.load(store_dir, backend=backend)

    hits = reloaded.search("Quelles couleurs décorent Bab Boujloud ?", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.doc_id == "doc_bab_boujloud"

    eval_q = [
        RetrievalEvalQuestion(
            question_id="t1",
            question="Qui a fondé Al Quaraouiyine en 859 ?",
            expected_doc_ids=["doc_quaraouiyine"],
            expected_keywords=["Fatima", "859"],
        ),
        RetrievalEvalQuestion(
            question_id="t2",
            question="Couleurs de la porte Bab Boujloud",
            expected_doc_ids=["doc_bab_boujloud"],
            expected_keywords=["bleue", "verte"],
        ),
    ]
    res = evaluate_retrieval_recall_at_k(reloaded, eval_q, k=2)
    assert res["recall_at_2"] == 1.0


def test_40_retrieval_eval_questions_and_measured_metrics_exist() -> None:
    """Vérifie le jeu des 40 questions annotées et le fichier de métriques réelles Rappel@5 >= 0,80."""
    eval_path = PROJECT_ROOT / "data" / "corpus" / "rag_retrieval_eval_40.json"
    questions = load_retrieval_eval_questions(eval_path)
    assert len(questions) == 40
    assert len({q.question_id for q in questions}) == 40

    metrics_path = PROJECT_ROOT / "results" / "rag_retrieval_metrics.json"
    assert metrics_path.exists(), "Exécutez scripts/index_and_eval_rag.py pour générer les métriques réelles."
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["num_questions"] == 40
    assert metrics["recall_at_5"] >= 0.80, f"Rappel@5 réel insuffisant : {metrics['recall_at_5']}"
