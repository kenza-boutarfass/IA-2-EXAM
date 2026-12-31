"""Script de construction de l'index FAISS hybride et d'évaluation Rappel@5 sur 40 questions (Tâche 06).

Exécution :
    python scripts/index_and_eval_rag.py

Produit :
- `data/vector_store/fes_corpus.faiss` + `fes_chunks.json` (ignorés par Git)
- `results/rag_retrieval_metrics.json` (résultats bruts réels du Rappel@1, @3, @5 et MRR@5 — L4)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.reproducibility import set_global_seed
from src.rag.corpus import chunk_corpus_documents
from src.rag.evaluation import evaluate_retrieval_recall_at_k, load_retrieval_eval_questions
from src.rag.retriever import DEFAULT_EMBEDDING_MODEL, HybridFAISSRetriever, SentenceTransformerBackend


def main() -> None:
    set_global_seed(42)

    corpus_dir = PROJECT_ROOT / "data" / "corpus"
    inventory_csv = corpus_dir / "corpus_inventory.csv"
    eval_json = corpus_dir / "rag_retrieval_eval_40.json"
    store_dir = PROJECT_ROOT / "data" / "vector_store"
    out_metrics = PROJECT_ROOT / "results" / "rag_retrieval_metrics.json"

    t0 = time.perf_counter()
    chunks = chunk_corpus_documents(inventory_csv, corpus_dir, max_chars=750, overlap_chars=120)
    print(f"Passages extraits : {len(chunks)} chunks sourcés depuis {inventory_csv.name}", flush=True)

    backend = SentenceTransformerBackend(model_name=DEFAULT_EMBEDDING_MODEL)
    retriever = HybridFAISSRetriever.build_from_chunks(chunks, backend=backend, dense_weight=0.55)
    retriever.save(store_dir)
    index_time = round(time.perf_counter() - t0, 2)
    print(f"Index FAISS + BM25 construit et sauvegardé en {index_time}s dans {store_dir}", flush=True)

    questions = load_retrieval_eval_questions(eval_json)
    t1 = time.perf_counter()
    metrics = evaluate_retrieval_recall_at_k(retriever, questions, k=5)
    eval_time = round(time.perf_counter() - t1, 2)

    metrics["embedding_model"] = DEFAULT_EMBEDDING_MODEL
    metrics["num_chunks"] = len(chunks)
    metrics["index_build_time_sec"] = index_time
    metrics["eval_time_sec"] = eval_time
    metrics["avg_query_latency_ms"] = round((eval_time / max(1, len(questions))) * 1000.0, 2)

    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {k: v for k, v in metrics.items() if k != "details"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
