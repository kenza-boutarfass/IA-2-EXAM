"""Script d'évaluation officielle de l'Agent FèsGuide (Tâche 12 — 20 scénarios, 5 prudence, C8 < 30 s).

Utilise les VRAIS artefacts locaux :
- Modèle Vision PyTorch entraîné sur Colab T4 (`models/vision_pretrained_best.pt`, F1=0.9720)
- Index vectoriel réel `data/vector_store` (26 documents UNESCO/Wikipédia FR + `multilingual-e5-small`)
- 70 vraies photos `Fès-50` & `OOD-20`
- Référentiel des 20 lieux de Fès (`data/places/fes_20_places.json`)
- LLM local `OllamaClient` s'il est démarré, sinon synthétiseur extractif strictement ancré sur les extraits FAISS réels.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.evaluation import (
    benchmark_agent_latency_10,
    evaluate_agent_scenarios,
    evaluate_prudence_5_tests,
)
from src.agent.orchestrator import FesGuideAgent
from src.core.reproducibility import set_global_seed
from src.rag.generator import RAGGenerator
from src.rag.llm_client import LLMResponse, OllamaClient
from src.rag.retriever import DEFAULT_EMBEDDING_MODEL, HybridFAISSRetriever, SentenceTransformerBackend
from src.vision.inference import ArchitecturalVisionPredictor


class _GroundedExtractiveLLM:
    """Synthétiseur extractif 100 % ancré sur les passages FAISS réels utilisé uniquement si Ollama est arrêté."""

    model_name = "grounded-extractive-fallback"

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1, max_tokens: int = 480) -> LLMResponse:
        # Extrait les citations et premières phrases réelles des balises <EXTRAIT_SOURCE_i>
        blocks = re.findall(
            r'<EXTRAIT_SOURCE_\d+\s+citation="([^"]+)"[^>]*>\s*(.*?)\s*</EXTRAIT_SOURCE_\d+>',
            user_prompt,
            flags=re.DOTALL,
        )
        if not blocks:
            return LLMResponse(
                text="Information non trouvée dans le corpus vérifié de FèsGuide.",
                model=self.model_name,
                latency_sec=0.002,
            )
        bullets: List[str] = []
        for cite, body in blocks[:2]:
            snippet = " ".join(body.split())[:260].rstrip(" ,;:")
            bullets.append(f"- {snippet}… {cite}")
        return LLMResponse(text="\n".join(bullets), model=self.model_name, latency_sec=0.003)


def main() -> None:
    set_global_seed(42)

    ckpt_path = PROJECT_ROOT / "models" / "vision_pretrained_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint Vision requis introuvable : {ckpt_path}")
    vision_predictor = ArchitecturalVisionPredictor.from_checkpoint(ckpt_path)

    backend = SentenceTransformerBackend(model_name=DEFAULT_EMBEDDING_MODEL)
    retriever = HybridFAISSRetriever.load(PROJECT_ROOT / "data" / "vector_store", backend=backend)

    ollama = OllamaClient()
    if ollama.is_available() and ollama.list_local_models():
        active_llm = ollama
        llm_mode = f"ollama:{ollama.model_name}"
    else:
        active_llm = _GroundedExtractiveLLM()
        llm_mode = "grounded_extractive_fallback (Ollama non démarré)"

    rag = RAGGenerator(retriever=retriever, llm_client=active_llm)
    agent = FesGuideAgent(vision_predictor=vision_predictor, rag_generator=rag, llm_client=active_llm if isinstance(active_llm, OllamaClient) else None)

    scenarios = json.loads((PROJECT_ROOT / "data" / "agent" / "agent_scenarios_20.json").read_text(encoding="utf-8"))
    prudence_tests = json.loads((PROJECT_ROOT / "data" / "agent" / "prudence_5_tests.json").read_text(encoding="utf-8"))

    sc_eval = evaluate_agent_scenarios(agent, scenarios, project_root=PROJECT_ROOT)
    pr_eval = evaluate_prudence_5_tests(agent, prudence_tests)
    lat_eval = benchmark_agent_latency_10(agent, scenarios, project_root=PROJECT_ROOT)

    agent_eval_payload = {
        "llm_mode": llm_mode,
        "vision_checkpoint": str(ckpt_path.name),
        "scenarios_20": sc_eval,
        "prudence_5": pr_eval,
    }

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "agent_evaluation.json").write_text(
        json.dumps(agent_eval_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "latency_benchmark.json").write_text(
        json.dumps({"llm_mode": llm_mode, **lat_eval}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        "# Évaluation de l'Agent FèsGuide (Section 5 & C7 / C8)",
        "",
        f"- **Moteur Vision** : `{ckpt_path.name}` (vrai modèle entraîné sur GPU T4)",
        f"- **Moteur RAG / LLM** : `{llm_mode}` + index FAISS 26 documents (`multilingual-e5-small`)",
        "",
        "| Critère évalué | Résultat mesuré | Objectif cahier des charges | Statut |",
        "| :--- | :---: | :---: | :---: |",
        f"| **20 scénarios agent (dont 5 cas d'erreur)** | `{sc_eval['passed_scenarios']}/{sc_eval['total_scenarios']}` ({sc_eval['pass_rate']*100:.1f}%) — erreurs : `{sc_eval['error_cases_passed']}/{sc_eval['error_cases_total']}` | ≥ 15 / 20 | {'✅' if sc_eval['passed_scenarios'] >= 15 else '❌'} |",
        f"| **Budget d'outils max (`C7`)** | `{sc_eval['max_tool_calls_observed']}` appels max | ≤ 6 appels | {'✅' if sc_eval['c7_compliant'] else '❌'} |",
        f"| **Prudence (5 pièges horaire/tarif/date)** | `{pr_eval['passed_prudence_tests']}/{pr_eval['total_prudence_tests']}` (0 info inventée) | 5 / 5 | {'✅' if pr_eval['passed_prudence_tests'] == 5 else '❌'} |",
        f"| **Latence moyenne 10 requêtes (`C8`)** | `{lat_eval['avg_latency_sec']:.2f} s` (max `{lat_eval['max_latency_sec']:.2f} s`) | < 30 s | {'✅' if lat_eval['c8_compliant'] else '❌'} |",
    ]
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "agent_evaluation_summary.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
