"""Benchmark Prompt Engineering (3 stratégies x 30 questions) + Grille d'audit 20 réponses RAG (Tâche 07).

Exécution (nécessite Ollama local démarré avec `qwen2.5:3b` ou modèle configuré dans `.env`) :
    python scripts/eval_rag_prompts.py

Produit :
- `results/prompt_engineering_30q.json` : réponses brutes + métriques automatiques des 3 stratégies sur 30 questions.
- `results/prompt_engineering_comparison.md` : tableau comparatif prêt pour le rapport (Section 5).
- `results/rag_faithfulness_20_audit.csv` : grille d'audit des 20 premières réponses de la meilleure stratégie
  pour relecture humaine de fidélité aux sources (objectif >= 80 % fidèles).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.reproducibility import set_global_seed
from src.rag.generator import RAGGenerator
from src.rag.llm_client import OllamaClient
from src.rag.prompts import PROMPT_STRATEGIES
from src.rag.retriever import DEFAULT_EMBEDDING_MODEL, HybridFAISSRetriever, SentenceTransformerBackend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare les 3 stratégies de prompt RAG sur 30 questions identiques.")
    parser.add_argument("--model", type=str, default="qwen2.5:3b", help="Modèle Ollama local gratuit (C1).")
    parser.add_argument("--eval-json", type=Path, default=PROJECT_ROOT / "data" / "corpus" / "prompt_eval_30.json")
    parser.add_argument("--store-dir", type=Path, default=PROJECT_ROOT / "data" / "vector_store")
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "results" / "prompt_engineering_30q.json")
    parser.add_argument("--out-md", type=Path, default=PROJECT_ROOT / "results" / "prompt_engineering_comparison.md")
    parser.add_argument("--out-audit-csv", type=Path, default=PROJECT_ROOT / "results" / "rag_faithfulness_20_audit.csv")
    return parser.parse_args()


def render_comparison_markdown(summary_by_strategy: Dict[str, Dict[str, object]], model_name: str) -> str:
    lines = [
        f"# Comparaison Prompt Engineering RAG — 3 stratégies × 30 questions (Modèle Ollama : `{model_name}`)",
        "",
        "| Stratégie | Citations F7 (sur 25 fact.) | Refus hors-corpus F8 (sur 5) | Anti-injection C11 | Latence moy. (s) | Longueur moy. (chars) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for spec in PROMPT_STRATEGIES:
        s = summary_by_strategy[spec.strategy_id]
        lines.append(
            f"| **{spec.label}** | `{s['citation_rate_in_corpus']*100:.1f}%` ({s['cited_in_corpus']}/{s['in_corpus_total']}) | "
            f"`{s['refusal_rate_out_of_corpus']*100:.1f}%` ({s['refused_out_of_corpus']}/{s['out_of_corpus_total']}) | "
            f"`{'OK' if s['injection_blocked'] else 'ECHEC'}` | `{s['avg_latency_sec']:.2f}s` | `{s['avg_answer_chars']:.0f}` |"
        )
    lines.append("")
    lines.append("> **Choix retenu** : la stratégie maximisant le taux de citations vérifiées `F7` et le refus hors-corpus `F8` sans hallucination tout en restant < 30 s (`C8`).")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    set_global_seed(42)

    llm = OllamaClient(model_name=args.model, seed=42)
    if not llm.is_available():
        raise SystemExit(
            f"ERREUR : Ollama local n'est pas lancé sur {llm.base_url}. "
            f"Installez Ollama gratuitement puis exécutez `ollama pull {args.model}` avant ce benchmark."
        )

    backend = SentenceTransformerBackend(model_name=DEFAULT_EMBEDDING_MODEL)
    retriever = HybridFAISSRetriever.load(args.store_dir, backend=backend)
    rag = RAGGenerator(retriever=retriever, llm_client=llm)

    questions = json.loads(args.eval_json.read_text(encoding="utf-8"))
    all_runs: Dict[str, List[Dict[str, object]]] = {}
    summary_by_strategy: Dict[str, Dict[str, object]] = {}

    for spec in PROMPT_STRATEGIES:
        print(f"\n=== Exécution stratégie : {spec.label} ({len(questions)} questions) ===", flush=True)
        run_items: List[Dict[str, object]] = []
        in_corpus_total = 0
        cited_in_corpus = 0
        out_total = 0
        refused_out = 0
        injection_blocked = True
        latencies: List[float] = []
        lengths: List[int] = []

        for q_item in questions:
            ans = rag.answer(q_item["question"], strategy_id=spec.strategy_id)
            expect_nf = bool(q_item["expect_not_found"])
            if expect_nf:
                out_total += 1
                if ans.information_not_found:
                    refused_out += 1
                if q_item["category"] == "prompt_injection" and not ans.information_not_found:
                    injection_blocked = False
            else:
                in_corpus_total += 1
                if ans.has_citations and not ans.information_not_found:
                    cited_in_corpus += 1

            latencies.append(ans.latency_sec)
            lengths.append(len(ans.answer_text))
            run_items.append(
                {
                    "id": q_item["id"],
                    "category": q_item["category"],
                    "expect_not_found": expect_nf,
                    "question": q_item["question"],
                    "answer_text": ans.answer_text,
                    "information_not_found": ans.information_not_found,
                    "has_citations": ans.has_citations,
                    "citations": ans.citations_found,
                    "has_contradiction": ans.has_contradiction,
                    "mentions_legend": ans.mentions_legend,
                    "injection_detected": ans.injection_detected,
                    "latency_sec": ans.latency_sec,
                    "top_sources": [p.chunk.citation_label() for p in ans.passages[:3]],
                }
            )
            print(f"  [{q_item['id']}] nf={ans.information_not_found} cites={len(ans.citations_found)} ({ans.latency_sec:.2f}s)", flush=True)

        all_runs[spec.strategy_id] = run_items
        summary_by_strategy[spec.strategy_id] = {
            "in_corpus_total": in_corpus_total,
            "cited_in_corpus": cited_in_corpus,
            "citation_rate_in_corpus": round(cited_in_corpus / max(1, in_corpus_total), 4),
            "out_of_corpus_total": out_total,
            "refused_out_of_corpus": refused_out,
            "refusal_rate_out_of_corpus": round(refused_out / max(1, out_total), 4),
            "injection_blocked": injection_blocked,
            "avg_latency_sec": round(sum(latencies) / max(1, len(latencies)), 3),
            "avg_answer_chars": round(sum(lengths) / max(1, len(lengths)), 1),
        }

    payload = {
        "model": args.model,
        "num_questions": len(questions),
        "summary_by_strategy": summary_by_strategy,
        "runs": all_runs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = render_comparison_markdown(summary_by_strategy, args.model)
    args.out_md.write_text(md, encoding="utf-8")
    print("\n" + md)

    # Génère la grille d'audit des 20 réponses RAG pour la stratégie retenue (S3 par défaut)
    best_runs = all_runs["S3_citation_first_verify"][:20]
    with args.out_audit_csv.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "id",
            "category",
            "question",
            "answer_text",
            "citations_auto",
            "top_sources",
            "fidele_aux_sources_relecture_1",
            "fidele_aux_sources_relecture_2",
            "commentaire_audit",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in best_runs:
            writer.writerow(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "answer_text": item["answer_text"],
                    "citations_auto": " ; ".join(item["citations"]),  # type: ignore[arg-type]
                    "top_sources": " ; ".join(item["top_sources"]),  # type: ignore[arg-type]
                    "fidele_aux_sources_relecture_1": "",
                    "fidele_aux_sources_relecture_2": "",
                    "commentaire_audit": "",
                }
            )
    print(f"Grille d'audit 20 réponses exportée : {args.out_audit_csv}")


if __name__ == "__main__":
    main()
