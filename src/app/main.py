"""Interface Web FèsGuide sous Gradio — Mode Touriste & Mode Guide culturel (F1 à F16, C12).

Lancement :
    python -m src.app.main
"""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
from PIL import Image

from src.agent.memory import ConversationMemory, GuideValidationStore
from src.agent.orchestrator import AgentResponse, FesGuideAgent
from src.app.pdf_generator import generate_visit_booklet_pdf
from src.core.config import PROJECT_ROOT
from src.rag.generator import RAGGenerator
from src.rag.llm_client import LLMResponse, OllamaClient
from src.rag.retriever import DEFAULT_EMBEDDING_MODEL, HybridFAISSRetriever, SentenceTransformerBackend
from src.vision.inference import ArchitecturalVisionPredictor, ImageUploadValidationError


class _ExtractiveFallbackLLM:
    """Repli extractif sourcé si Ollama local n'est pas lancé au moment de la démo."""

    model_name = "grounded-extractive-fallback"

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1, max_tokens: int = 480) -> LLMResponse:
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
        bullets = [f"- {' '.join(body.split())[:280].rstrip(' ,;:')}… {cite}" for cite, body in blocks[:2]]
        return LLMResponse(text="\n".join(bullets), model=self.model_name, latency_sec=0.003)


def build_runtime_agent(
    vision_ckpt: Optional[Path] = None,
    vector_store_dir: Optional[Path] = None,
) -> FesGuideAgent:
    """Instancie l'Agent complet avec les vrais modèles locaux (chargés une seule fois en mémoire — C8)."""
    ckpt = vision_ckpt or (PROJECT_ROOT / "models" / "vision_pretrained_best.pt")
    vision_predictor = ArchitecturalVisionPredictor.from_checkpoint(ckpt) if ckpt.exists() else None

    vstore = vector_store_dir or (PROJECT_ROOT / "data" / "vector_store")
    rag_gen = None
    ollama = OllamaClient()
    active_llm = ollama if (ollama.is_available() and ollama.list_local_models()) else _ExtractiveFallbackLLM()

    if (vstore / "fes_corpus.faiss").exists():
        backend = SentenceTransformerBackend(model_name=DEFAULT_EMBEDDING_MODEL)
        retriever = HybridFAISSRetriever.load(vstore, backend=backend)
        rag_gen = RAGGenerator(retriever=retriever, llm_client=active_llm)

    return FesGuideAgent(
        vision_predictor=vision_predictor,
        rag_generator=rag_gen,
        llm_client=active_llm if isinstance(active_llm, OllamaClient) else None,
    )


def create_gradio_app(agent: Optional[FesGuideAgent] = None) -> gr.Blocks:
    """Construit l'interface Web Gradio à 2 onglets : Touriste (F1–F15, C12) & Guide culturel (F16)."""
    active_agent = agent
    guide_store = active_agent.guide_store if active_agent is not None else GuideValidationStore()

    def _get_agent() -> FesGuideAgent:
        nonlocal active_agent
        if active_agent is None:
            active_agent = build_runtime_agent()
        return active_agent

    def handle_tourist_turn(
        user_msg: str,
        uploaded_file: Optional[str],
        simulate_outage: bool,
        chat_history: List[Dict[str, str]],
        mem: ConversationMemory,
    ) -> Tuple[List[Dict[str, str]], ConversationMemory, Optional[Image.Image], str, str, str, str]:
        if not user_msg or not user_msg.strip():
            return (
                chat_history,
                mem,
                None,
                "Saisissez une question ou chargez une photo (JPG/PNG ≤ 10 Mo).",
                json.dumps(mem.preferences.model_dump(), indent=2, ensure_ascii=False),
                "Aucun passage consulté.",
                "Aucun outil appelé.",
            )

        ag = _get_agent()
        img_path = Path(uploaded_file) if uploaded_file else None
        try:
            resp: AgentResponse = ag.run(
                user_msg.strip(),
                image_source=img_path,
                image_filename=img_path.name if img_path else None,
                memory=mem,
                simulate_access_outage=bool(simulate_outage),
            )
        except ImageUploadValidationError as exc:
            err_msg = f"**Erreur de chargement d'image (F1)** : {exc}"
            updated = list(chat_history) + [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": err_msg},
            ]
            return (
                updated,
                mem,
                None,
                err_msg,
                json.dumps(mem.preferences.model_dump(), indent=2, ensure_ascii=False),
                "Aucun passage consulté.",
                "Validation F1 rejetée avant inférence.",
            )

        updated_history = list(chat_history) + [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": resp.reply_text},
        ]

        gradcam_img: Optional[Image.Image] = None
        vision_md = "Aucune photo analysée sur ce tour."
        if resp.vision_result is not None:
            gradcam_img = resp.vision_result.gradcam_overlay
            top3_lines = "\n".join(
                f"- **#{t.rank} {t.label_fr}** : `{t.probability*100:.1f}%`" for t in resp.vision_result.top3
            )
            status_hdr = (
                "⚠️ **Doute détecté (F4 — classe non forcée)**"
                if resp.vision_result.is_uncertain
                else f"✅ **Reconnu : {resp.vision_result.predicted_label_fr}**"
            )
            vision_md = (
                f"{status_hdr}\n\n{top3_lines}\n\n"
                f"- Visages masqués (`C12`) : `{resp.vision_result.faces_masked}` | EXIF purgés : `Oui`"
            )

        sources_md = (
            "\n\n".join(
                f"**{s['citation']}** (score `{s['score']}`)\n> {s['excerpt'][:350]}…"
                for s in resp.sources[:4]
            )
            if resp.sources
            else "Aucun extrait RAG utilisé sur ce tour."
        )

        logs_md = "\n".join(
            f"{l.step}. `{l.tool_name}` — **{l.status}** ({l.latency_ms:.1f} ms) | {l.output_summary}"
            for l in resp.tool_logs
        ) or "Aucun outil appelé."
        logs_md = f"**Budget C7 : {resp.tool_call_count} / 6 appels | Latence : {resp.latency_sec:.2f} s**\n\n" + logs_md

        return (
            updated_history,
            mem,
            gradcam_img,
            vision_md,
            json.dumps(mem.preferences.model_dump(), indent=2, ensure_ascii=False),
            sources_md,
            logs_md,
        )

    def handle_purge_privacy(mem: ConversationMemory) -> Tuple[List[Dict[str, str]], ConversationMemory, None, str, str, str, str]:
        """Bouton Vie privée C12 : supprime immédiatement préférences et historique."""
        mem.purge()
        return (
            [],
            mem,
            None,
            "Session réinitialisée.",
            json.dumps(mem.preferences.model_dump(), indent=2, ensure_ascii=False),
            "Préférences et historique purgés (C12).",
            "Journal effacé.",
        )

    def handle_export_pdf(mem: ConversationMemory) -> str:
        """Génère et retourne le chemin du Carnet de visite PDF (F15)."""
        ag = _get_agent()
        narratives = [t.content for t in mem.history if t.role == "assistant"][-4:]
        vision_sum = None
        if mem.last_vision_is_uncertain:
            vision_sum = "Doute architectural signalé (F4 : élément potentiellement hors-classe du patrimoine européen d'entraînement)."
        elif mem.last_vision_label_fr:
            vision_sum = f"Élément architectural identifié : {mem.last_vision_label_fr} (Grad-CAM généré, visages masqués C12)."

        tmp_pdf = Path(tempfile.gettempdir()) / "fesguide_carnet_visite.pdf"
        generate_visit_booklet_pdf(
            output_path=tmp_pdf,
            preferences=mem.preferences.model_dump(),
            itinerary=mem.last_itinerary,
            narratives=narratives,
            sources=mem.last_sources,
            vision_summary=vision_sum,
            guide_contact=ag.places_graph.guide_directory,
        )
        return str(tmp_pdf)

    def handle_guide_save(topic: str, narrative: str, source_note: str, guide_name: str) -> str:
        if not topic.strip() or not narrative.strip():
            return "Veuillez renseigner au moins le sujet/monument et le récit validé."
        saved = guide_store.add_correction(
            topic_keyword=topic,
            corrected_narrative=narrative,
            source_note=source_note or "Validation guide culturel",
            guide_name=guide_name or "Guide culturel agréé (Fès)",
        )
        all_items = guide_store.list_corrections()
        lines = [f"✅ Correction enregistrée (`{saved.correction_id}`) et active immédiatement pour l'Agent.\n"]
        for c in reversed(all_items):
            lines.append(f"- **{c.topic_keyword}** ({c.validated_at}, {c.guide_name}) : {c.corrected_narrative} *[{c.source_note}]*")
        return "\n".join(lines)

    def handle_guide_refresh() -> str:
        all_items = guide_store.list_corrections()
        if not all_items:
            return "Aucune correction de guide enregistrée pour le moment."
        return "\n".join(
            f"- **{c.topic_keyword}** ({c.validated_at}, {c.guide_name}) : {c.corrected_narrative} *[{c.source_note}]*"
            for c in reversed(all_items)
        )

    with gr.Blocks(title="FèsGuide — Patrimoine, Vision & Agent IA") as demo:
        gr.Markdown(
            "# FèsGuide — Guide architectural, historique sourcé & agentique de la médina de Fès\n"
            "*Confidentialité C12 : zéro géolocalisation suivie, masquage automatique des visages et purge de session en un clic.*"
        )

        mem_state = gr.State(value=ConversationMemory())

        with gr.Tabs():
            with gr.Tab("Mode Touriste (F1–F15)"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(label="Dialogue avec FèsGuide (Mémoire F14)", height=380)
                        user_input = gr.Textbox(
                            label="Votre demande en français",
                            placeholder="Ex. : J'aime les médersas, j'ai trois heures et je marche lentement.",
                        )
                        with gr.Row():
                            send_btn = gr.Button("Envoyer", variant="primary")
                            purge_btn = gr.Button("Supprimer mes préférences (C12)", variant="stop")
                            pdf_btn = gr.Button("Générer mon carnet de visite PDF (F15)")
                        pdf_file_out = gr.File(label="Carnet de visite PDF téléchargeable (F15)")

                    with gr.Column(scale=2):
                        photo_upload = gr.File(
                            label="Photo d'architecture (JPG/PNG ≤ 10 Mo — F1)",
                            file_types=[".jpg", ".jpeg", ".png"],
                            type="filepath",
                        )
                        outage_toggle = gr.Checkbox(
                            label="Simuler une panne de l'outil d'accès (Test F12 / Scénario 2)",
                            value=False,
                        )
                        gradcam_out = gr.Image(label="Superposition Grad-CAM (F3) sur image anonymisée (C12)", type="pil")
                        vision_info = gr.Markdown(label="Résultat Vision Top-3 / Doute OOD")
                        prefs_json = gr.Code(label="Préférences mémorisées (F5 / F14)", language="json")

                with gr.Accordion("Extraits RAG consultables (F6) & Journal des outils (F16 / C7)", open=False):
                    sources_out = gr.Markdown()
                    logs_out = gr.Markdown()

                send_btn.click(
                    fn=handle_tourist_turn,
                    inputs=[user_input, photo_upload, outage_toggle, chatbot, mem_state],
                    outputs=[chatbot, mem_state, gradcam_out, vision_info, prefs_json, sources_out, logs_out],
                )
                purge_btn.click(
                    fn=handle_purge_privacy,
                    inputs=[mem_state],
                    outputs=[chatbot, mem_state, gradcam_out, vision_info, prefs_json, sources_out, logs_out],
                )
                pdf_btn.click(fn=handle_export_pdf, inputs=[mem_state], outputs=[pdf_file_out])

            with gr.Tab("Mode Guide culturel — Validation & Corrections (F16)"):
                gr.Markdown(
                    "### Valider ou corriger un récit historique ou un point contesté\n"
                    "Les corrections enregistrées ici sont immédiatement prioritaires dans les réponses de FèsGuide."
                )
                guide_topic = gr.Textbox(label="Monument ou mot-clé concerné", placeholder="Ex. : Bou Inania, fondation de Fès")
                guide_narrative = gr.Textbox(label="Récit validé / corrigé", lines=4)
                guide_source = gr.Textbox(label="Référence / source documentaire", placeholder="Ex. : Inventaire Ministère de la Culture 2026")
                guide_author = gr.Textbox(label="Nom du guide culturel", value="Guide culturel agréé (Fès)")
                with gr.Row():
                    save_guide_btn = gr.Button("Enregistrer la correction (F16)", variant="primary")
                    refresh_guide_btn = gr.Button("Actualiser la liste")
                guide_list_md = gr.Markdown(value=handle_guide_refresh())

                save_guide_btn.click(
                    fn=handle_guide_save,
                    inputs=[guide_topic, guide_narrative, guide_source, guide_author],
                    outputs=[guide_list_md],
                )
                refresh_guide_btn.click(fn=handle_guide_refresh, inputs=[], outputs=[guide_list_md])

    return demo


def main() -> None:
    app = create_gradio_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
